from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from xdsl.dialects.builtin import TensorType
from xdsl.ir import Dialect
from xdsl.irdl import IRDLOperation, irdl_op_definition, result_def, traits_def, var_operand_def
from xdsl.traits import Pure

from merlin.compiler.discovery import discover
from merlin.compiler.discovery.dispatch_proof import dispatch_certificate, dispatch_egraph
from merlin.compiler.discovery.residency import grouped_product_regions, shared_operand_regions
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import PlacementError, place
from merlin.contracts import load_design
from merlin.contracts.hardware.facts import derive
from merlin.contracts.numerics.formats import mapping_formats
from merlin.contracts.numerics.readout import evaluate


@irdl_op_definition
class Producer(IRDLOperation):
    name = "atlas.qlinear"
    args = var_operand_def(TensorType)
    output = result_def(TensorType)
    traits = traits_def(Pure())


DIALECTS = (Dialect("atlas", [Producer], []),)
SPEC = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
TYPE = "tensor<2x4xbf16>"
ID = "affine_map<(i, j) -> (i, j)>"
ITERATORS = '["parallel", "parallel"]'


@pytest.fixture
def design():
    return load_design(SPEC)


def producer(name, source="%a"):
    return f'%{name} = "atlas.qlinear"({source}, %b, %c, %d) {{prov.region_id = "{name}"}} : ({TYPE}, {TYPE}, {TYPE}, {TYPE}) -> {TYPE}'


def add(name, lhs, rhs):
    return f"""
      %{name}_empty = tensor.empty() : {TYPE}
      %{name} = linalg.generic {{indexing_maps = [{ID}, {ID}, {ID}], iterator_types = {ITERATORS}}}
          ins({lhs}, {rhs} : {TYPE}, {TYPE}) outs(%{name}_empty : {TYPE})
          attrs = {{prov.aten = "aten.add.Tensor", prov.original_sites = ["{name}"]}} {{
      ^bb0(%x: bf16, %w: bf16, %out: bf16):
        %sum = arith.addf %x, %w : bf16
        linalg.yield %sum : bf16
      }} -> {TYPE}
    """


def relu(name, value):
    return f"""
      %{name}_empty = tensor.empty() : {TYPE}
      %{name} = linalg.generic {{indexing_maps = [{ID}, {ID}], iterator_types = {ITERATORS}}}
          ins({value} : {TYPE}) outs(%{name}_empty : {TYPE})
          attrs = {{prov.aten = "aten.relu.default", prov.original_sites = ["{name}"]}} {{
      ^bb0(%x: bf16, %out: bf16):
        %zero = arith.constant 0.0 : bf16
        %negative = arith.cmpf olt, %x, %zero : bf16
        %y = arith.select %negative, %zero, %x : bf16
        linalg.yield %y : bf16
      }} -> {TYPE}
    """


def program(body, outputs="%y"):
    result_types = ", ".join([TYPE] * len(outputs.split(",")))
    signature = f"({result_types})" if "," in outputs else TYPE
    return f"""
    func.func @forward(%a: {TYPE}, %b: {TYPE}, %c: {TYPE}, %d: {TYPE}) -> {signature} {{
      {body}
      return {outputs} : {result_types}
    }}
    """


def selected(text, design):
    return [region for _, region, _ in place(text, [design], dialects=DIALECTS).regions]


def test_declared_readout_and_evidence(design):
    text = program(producer("root") + add("sum_site", "%root", "%a") + relu("y", "%sum_site"))
    placement = place(text, [design], dialects=DIALECTS)
    site, = placement.sites
    assert (site.site, site.kind, site.shape, site.variant) == ("root", "float", [2, 4], 2)
    assert [row.get("absorbs") for row in site.alternatives] == [None, 0, 1, 2]
    unit, region, names = placement.regions[0]
    assert names == ["root"]
    assert region["ops"] == [0, 2, 4]
    assert region["original_sites"] == ["sum_site", "y"]
    assert region["parameters"]["epilogue"] == [
        {"family": "add", "flow_input": 0, "sides": [{"input": 1, "value": "arg:0", "projection": "identity"}],
         "ops": [2]},
        {"family": "relu", "flow_input": 0, "sides": [], "ops": [4]},
    ]
    smaller = place(text, [design], {"sites": {"root": {"unit": unit, "variant": 1}}}, dialects=DIALECTS)
    assert smaller.regions[0][1]["ops"] == [0, 2]
    module = ir.parse(text, dialects=DIALECTS)
    report = discover(design, module)
    assert report["device_execution"] == "unverified"
    evidence = report["proof_obligations"]["dispatch"]
    assert len(evidence["regions"]) == 3
    assert evidence["regions"][2]["laws"] == []
    assert report["proof_obligations"]["readouts"] == []
    with pytest.raises(ValueError, match="region0.*declared producer"):
        dispatch_certificate(evidence)
    with pytest.raises(ValueError, match="region0.*declared producer"):
        dispatch_egraph(design, module, report)
    assert derive(design).facts["readouts"]["bf16_scaled"]["bits"] == 16
    assert mapping_formats(design, "mxu1_matmul")["static_int8_adapter"]["readout"] is None
    with pytest.raises(ValueError, match="bf16_scaled.*target implementation"):
        evaluate(design, "bf16_scaled", 0)


@pytest.mark.parametrize("old,new", [
    ("aten.relu.default", "aten.abs.default"),
    ("cmpf olt", "cmpf ogt"),
    ("0.0 : bf16", "-0.0 : bf16"),
    ("arith.select %negative, %zero, %x", "arith.select %negative, %x, %zero"),
    ("arith.select %negative, %zero, %x", "arith.select %negative, %out, %x"),
    ('prov.aten = "aten.relu.default"', "prov.aten = 1 : i64"),
    ('prov.original_sites = ["y"]', "prov.original_sites = 1 : i64"),
    ('prov.original_sites = ["y"]', "prov.original_sites = [1 : i64]"),
    ("outs(%y_empty", "outs(%a"),
    ("cmpf olt, %x, %zero", "cmpf olt, %x, %external"),
])
def test_mismatched_family_body_is_refused(design, old, new):
    text = program("%external = arith.constant 1.0 : bf16\n" + producer("root") + relu("y", "%root"))
    region, = selected(text.replace(old, new), design)
    assert region["ops"] == [1]


@pytest.mark.parametrize("attr", ['prov.region_id = 1 : i64', 'prov.original_sites = [1 : i64]'])
def test_malformed_producer_provenance_is_refused(design, attr):
    text = program(producer("root").replace('prov.region_id = "root"', attr) + relu("y", "%root"))
    assert selected(text, design) == []


@pytest.mark.parametrize("side, projection, accepted", [
    ("tensor<4xbf16>", "j", True),
    ("tensor<1x4xbf16>", "0, j", True),
    ("tensor<2xbf16>", "i", False),
])
def test_feature_projection(design, side, projection, accepted):
    mapping = f"affine_map<(i, j) -> ({projection})>"
    member = add("y", "%root", "%a").replace(f"{ID}, {ID}, {ID}", f"{ID}, {mapping}, {ID}")
    text = program(producer("root", "%b") + member.replace(f"%a : {TYPE}, {TYPE}", f"%a : {TYPE}, {side}"))
    region, = selected(text.replace(f"%a: {TYPE}", f"%a: {side}"), design)
    steps = region["parameters"]["epilogue"]
    if accepted:
        assert steps[0]["sides"] == [{"input": 1, "value": "arg:0", "projection": "feature"}]
    else:
        assert steps == []


@pytest.mark.parametrize("scenario", ["late_side", "root_fanout", "destination_fanout"])
def test_unavailable_boundary_refuses_prefix(design, scenario):
    root = producer("root")
    if scenario == "late_side":
        text = program(root + relu("side", "%a") + add("y", "%root", "%side"))
    else:
        extra = "%root" if scenario == "root_fanout" else "%y_empty"
        text = program(root + relu("y", "%root"), f"%y, {extra}")
    region, = selected(text, design)
    assert region["ops"] == [0]


@pytest.mark.parametrize("prefix", [False, True])
def test_two_roots_leave_shared_add_outside(design, prefix):
    body = producer("left") + producer("right")
    body += relu("l", "%left") + relu("r", "%right") if prefix else ""
    body += add("y", "%l" if prefix else "%left", "%r" if prefix else "%right")
    text = program(body)
    regions = selected(text, design)
    assert [len(region["ops"]) for region in regions] == [1 + prefix, 1 + prefix]
    module = ir.parse(text, dialects=DIALECTS)
    ops = list(ir.entry_function(module).body.block.ops)
    bare = [r for r in discover(design, module)["regions"] if len(r["ops"]) == 1]
    assert len(bare) == 2
    assert not shared_operand_regions(design, ops, bare)
    assert not list(grouped_product_regions(ops, bare))


def test_declared_producer_refuses_interface_lowering(design):
    text = program(producer("root") + relu("y", "%root"))
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    with pytest.raises(PlacementError, match=r"root: merlin lower cannot outline declared producer atlas\.qlinear"):
        lower_prepared(replace(prepared, dialects=DIALECTS), [design])


def test_unregistered_producer_stays_outside_discovery(design):
    text = program(producer("root") + relu("y", "%root"))
    assert place(text, [design]).regions == []


def test_epilogue_family_must_be_declared(design):
    software = deepcopy(design.software)
    software["readout_bindings"]["mxu1_matmul"]["bf16_scaled"]["epilogue"]["families"].append("abs")
    with pytest.raises(ValueError, match="bf16_scaled: invalid epilogue producers or family IDs"):
        replace(design, software=software)


@pytest.mark.parametrize("field, value, error", [
    (("flow", "inputs"), [0, 0], "flow"),
    (("sides", "0"), {"0": {"format": "result", "projections": ["identity"]}}, "side inputs"),
    (("stages", 0, 0, 1, 0, 3, 0, 0), None, "canonical epilogue stage"),
    (("stages", 0, 0, 1, 0, 3, 0, 0), ["arg", 3, 2], "canonical epilogue stage"),
    (("stages", 0, 0, 1, 0, 3, 0, 0), ["arg", 3, 1], "canonical epilogue stage"),
    (("stages", 0, 0, 0), ["bf16", "bf16", "bf16", "bf16"], "canonical epilogue stage"),
])
def test_invalid_family_declaration(design, field, value, error):
    software = deepcopy(design.software)
    parent = software["epilogue_families"]["add"]
    for component in field[:-1]:
        parent = parent[component]
    parent[field[-1]] = value
    with pytest.raises(ValueError, match=error):
        replace(design, software=software)
