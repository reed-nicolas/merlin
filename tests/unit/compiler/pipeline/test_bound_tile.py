import json
from pathlib import Path

import pytest
from xdsl.dialects.builtin import StringAttr

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.tiles import SOURCE, TILE, materialize_tiles, reference_recipe, tile_program
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import PlacementError
from merlin.contracts import load_design
from merlin.oot.repository.forms import forms_of


def test_only_bound_source_tiles_can_dispatch():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu1_matmul"
    source = tile_program(design, mapping, seeded=True).replace(TILE, SOURCE)
    module = ir.parse(source)
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    with pytest.raises(InterfaceError, match="bound numerical recipe"):
        materialize_tiles(module, [design], {**recipe, "contract_sha256": "0" * 64})
    assert materialize_tiles(module, [design], recipe)[0]["mapping"] == mapping
    assert verify(module, [design]) == {"dispatches": {"atlas": 1}, "contractions": {"atlas": 1}, "host_ops": 0}
    assert forms_of(ir.print_generic(module))[0]["form"] == "dispatch_tile"
    tile = next(op for op in module.walk() if ir.op_name(op) == TILE)
    tile.attributes["mapping"] = StringAttr("mxu0_matmul")
    with pytest.raises(InterfaceError, match="contract digest"):
        verify(module, [design])


def test_seeding_requires_an_instruction_for_loading_the_partial():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    assert tile_program(design, "mxu0_matmul", seeded=True)
    stages = design.software["mappings"]["mxu0_matmul"]["stages"]
    stages[:] = [stage for stage in stages if stage["role"] != "load_seed"]
    with pytest.raises(InterfaceError, match="instruction bindings"):
        tile_program(design, "mxu0_matmul", seeded=True)


@pytest.mark.parametrize(("target", "mapping"), [
    ("gemmini", "matmul"), ("atlas", "mxu1_matmul"), ("mx_gemmini", "projection"),
])
def test_bound_tile_is_a_placement_site_with_only_its_verified_route(target, mapping):
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs" / target / "spec")
    text = tile_program(design, mapping).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    recipe = reference_recipe(design, mapping)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    site, = lowered.placement["sites"]
    assert (site["kind"], site["placed"], site["why"]) == ("bound_tile", design.name, "bound numerical recipe")
    assert [row["unit"] for row in site["alternatives"]] == [design.name]
    assert lowered.placement["sites_by_placement"] == {design.name: 1}
    assert lowered.placement["dispatches"] == 1
    search = lowered.dispatch_search
    alternative, = search["alternatives"]
    assert alternative["signature"]["contract_sha256"] == recipe["contract_sha256"]
    assert search["selected"] == search["baseline"] == [alternative["id"]]
    plan["placement"]["automatic"]["selections"] = {search["program_key"]: search["selected"]}
    assert lower_prepared(prepared, [design], plan, tile_recipe=recipe).text == lowered.text
    assert search["trial_queue"] == []
    plan["placement"]["sites"] = {site["site"]: "host"}
    with pytest.raises(PlacementError, match="only has its verified route"):
        lower_prepared(prepared, [design], plan, tile_recipe=recipe)


def test_reuse_needs_a_live_ssa_edge_and_an_unobserved_partial():
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import reuse_candidates, tile_op

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, "mxu1_matmul"))
    function = ir.entry_function(module)
    block = function.body.block
    first, ret = block.ops
    second = tile_op(design, "mxu1_matmul", [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight", "retain_rounded_partial"]
    source = ir.print_generic(module).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    lowered = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}},
                            tile_recipe=reference_recipe(design, "mxu1_matmul"))
    search = lowered.dispatch_search
    producer, consumer = search["selected"]
    assert search["selected_edges"] == [
        {"operation": 1, "operand": 2, "value": "op:0:0", "producer": producer, "consumer": consumer},
    ]
    # Observing the intermediate output prevents folding its readout away.
    block.erase_op(block.last_op)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight"]


def test_selected_residency_is_verified_against_the_actual_ssa():
    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import reuse_options, select_reuse, tile_op
    from merlin.compiler.placement import PlacementError

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu0_matmul"
    module = ir.parse(tile_program(design, mapping))
    function = ir.entry_function(module)
    block = function.body.block
    first, ret = block.ops
    second = tile_op(design, mapping, block.args)
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))

    option, = reuse_options(function, [design], "current")
    assert option["id"] != reuse_options(function, [design], "other")[0]["id"]
    with pytest.raises(PlacementError, match="unknown"):
        select_reuse(module, [option], ["0" * 64])
    select_reuse(module, [option], [option["id"]])
    assert verify(module, [design])["dispatches"] == {"atlas": 2}

    second.operands = (block.args[0], block.args[0])
    with pytest.raises(InterfaceError, match="legal residency edge"):
        verify(module, [design])


def test_reference_resolves_bound_source_and_interface_tiles():
    import numpy as np

    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    text = tile_program(design, "mxu0_matmul")
    inputs = [np.zeros((32, 32), dtype=reference.storage_dtype("f8E4M3FN")) for _ in range(2)]
    inputs[0][0, 0], inputs[1][0, 0] = 1, -2
    expected = np.zeros((32, 32), dtype=reference.storage_dtype("bf16"))
    expected[0, 0] = -2
    for source in (text.replace(TILE, SOURCE), text):
        actual, = reference.evaluate(reference.parse(source), inputs, evaluate_bound=evaluator([design]))
        assert exact_words(actual, expected)
        mutated = expected.copy()
        mutated.view(np.uint16)[0, 1] = 0x8000  # Negative zero is a different BF16 word.
        assert not exact_words(actual, mutated)


def test_tile_admission_is_limited_to_verified_values(tmp_path):
    from functools import partial
    from types import SimpleNamespace

    from xdsl.dialects.tensor import EmptyOp

    from merlin.compiler.frontend import FrontendRefusal
    from merlin.compiler.frontend.bundle import Argument, Program, Result, TensorRef
    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.compiler.interface.tiles import verified_tile_values
    from merlin.infra.artifacts import file_sha256

    mapping = "test_tile"
    row = {
        "tile": (2, 2, 2), "transpose_weights": False, "reduction": "sum",
        "operand_storage": "buffer", "result_storage": "buffer",
        "stages": [{"role": role, "instruction": role} for role in ("load_weights", "first_product", "readout")],
    }
    design = SimpleNamespace(
        name="fixture", sha256="1" * 64, isa={"instructions": []},
        software={"mappings": {mapping: row}, "configuration": {}},
        numerics={
            "reductions": {"sum": {
                "operand": "word", "partial_sum": "word", "accumulator": "word", "result": "word",
                "mac": None, "add": None, "readout": None,
            }},
            "formats": {"word": {"kind": "signed_integer", "bits": 16}}, "functions": {},
        },
        memory=lambda _: {}, reduction_policy=lambda _: {},
    )
    module = ir.parse(tile_program(design, mapping).replace(TILE, SOURCE))
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    verify_tiles = partial(verified_tile_values, designs=[design], recipe=recipe, mappings=[mapping])

    def tensor(value):
        return TensorRef(str(value.type.element_type), value.type.get_shape(), "", "")

    model = tmp_path / "model.mlir"
    arguments = tuple(Argument(i, str(i), "input", tensor(value)) for i, value in enumerate(op.operands))
    results = (Result(0, tensor(op.results[0])),)

    def make_program():
        model.write_text(ir.print_generic(module))
        return Program("forward", tmp_path, "forward", arguments, results, {
            "files": {"model.mlir": {"sha256": file_sha256(model)}}, "census": {"integer_contractions": 0},
        })

    program = make_program()
    assert prepare_program(program, "as_authored", verify_tiles=verify_tiles)
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(program, "as_authored")
    with pytest.raises(InterfaceError, match="unavailable"):
        prepare_program(program, "as_authored", verify_tiles=partial(verify_tiles, mappings=[]))
    op.parent_block().insert_op_before(EmptyOp([], op.results[0].type), op)
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(make_program(), "as_authored", verify_tiles=verify_tiles)


@pytest.mark.parametrize("mapping", ["mxu0_matmul", "mxu1_matmul"])
def test_chain_preserves_reuse_and_pinned_edges(mapping):
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import tile_op
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words
    import numpy as np

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, mapping))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    second = tile_op(design, mapping, [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module).replace(TILE, SOURCE))

    def lower(**options):
        plan = {"schema": "merlin.plan", "placement": {"automatic": options}}
        return lower_prepared(prepared, [design], plan, tile_recipe=reference_recipe(design, mapping))

    before = lower().dispatch_search
    candidates = before["tile_reuse_candidates"]
    assert [r["kind"] for r in candidates] == ["retain_weight", "retain_rounded_partial"]
    key = before["program_key"]
    reuse = {key: [r["id"] for r in candidates]}
    after = lower(fusion={"prefer": ["chain"]}, tile_reuse=reuse)
    search = after.dispatch_search
    assert after.text.count('"merlin_iface.dispatch"') == after.placement["dispatches"] == 1
    assert after.text.count('"merlin_iface.tile"') == 2 and 'schedule = "chain"' in after.text
    selected, = (row for row in search["alternatives"] if row["id"] in search["selected"])
    assert selected["members"] == before["selected"]
    broken = ir.parse(after.text)
    tile = next(op for op in broken.walk() if ir.op_name(op) == TILE)
    tile.attributes["design_sha256"] = StringAttr("0" * 64)
    with pytest.raises(InterfaceError):
        verify(broken)
    assert search["selected_edges"] == before["selected_edges"]
    assert search["selected_tile_reuse"] == search["tile_reuse_candidates"] == candidates
    saved = json.loads(Path(__file__).with_name("atlas_chain_plan.json").read_text())[mapping]
    replay = lower(**saved)
    assert replay.dispatch_search["status"] == "replayed"
    assert saved == {"selections": {key: search["selected"]}, "tile_reuse": reuse}
    assert replay.text == after.text
    assert replay.dispatch_search["selected"] == search["selected"]
    assert replay.dispatch_search["selected_tile_reuse"] == candidates
    data = [np.full((32, 32), 0x38, dtype=np.uint8).view(reference.storage_dtype("f8E4M3FN"))] * 2

    def run(text):
        return reference.evaluate(reference.parse(text), data, evaluate_bound=evaluator([design]))[0]
    assert exact_words(run(after.text), run(lower().text))


@pytest.fixture
def packed_product():
    return _packed_product(load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"))


@pytest.fixture
def projection_product(tmp_path):
    import subprocess
    import sys

    export = Path(__file__).resolve().parents[4] / "examples/designs/atlas/experiments/shared_input.py"
    subprocess.run([sys.executable, export, tmp_path / "spec"], check=True)
    return _packed_product(load_design(tmp_path / "spec"))


def _packed_product(design):
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region
    from merlin.compiler.interface.tiles import tile_op

    bf = builtin.TensorType(builtin.bf16, (32, 32))
    types = [bf, builtin.TensorType(builtin.i8, (32, 32)), builtin.TensorType(builtin.i32, (32, 1)),
             builtin.TensorType(builtin.bf16, (32,))]
    block = Block(arg_types=types)
    q = tile_op(design, "vpu_quantize_static", block.args[:1], exponent=-1)
    linear = tile_op(design, "mxu1_scaled_bias", [*q.results, *block.args[1:]])
    relu = tile_op(design, "vpu_relu", linear.results)
    block.add_ops([q, linear, relu, func.ReturnOp(relu.results[0])])
    module = builtin.ModuleOp([func.FuncOp("forward", (types, [bf]), Region(block))])
    recipes = [reference_recipe(design, op.attributes["mapping"].data) for op in (q, linear, relu)]
    text = ir.print_generic(module).replace(TILE, SOURCE)
    return design, text, recipes


def test_two_result_quantizer_in_a_bound_chain(packed_product):
    import numpy as np
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design, text, recipes = packed_product
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["chain"]}}}}
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    with pytest.raises(InterfaceError, match="recipe"):
        lower_prepared(prepared, [design], plan, tile_recipe=recipes[1:])
    from types import SimpleNamespace
    from merlin.oot.repository.forms import supports_region
    manifest = SimpleNamespace(accepts=("dispatch_tile",), dispatch_schedules=("chain",),
                               tile_mappings=("mxu1_scaled_bias", "vpu_relu"))

    def compile():
        return lower_prepared(prepared, [design], plan, tile_recipe=recipes,
                              supports_region=lambda region: supports_region(manifest, region))

    assert '"merlin_iface.dispatch"' not in compile().text
    manifest.tile_mappings += ("vpu_quantize_static",)
    manifest.dispatch_schedules = ()
    assert '"merlin_iface.dispatch"' not in compile().text
    manifest.dispatch_schedules = ("chain",)
    result = compile()
    assert result.text.count('"merlin_iface.dispatch"') == 1
    assert [edge["value"] for edge in result.dispatch_search["selected_edges"]] == ["op:0:0", "op:0:1", "op:1:0"]
    dtype = reference.storage_dtype("bf16")
    data = [np.ones((32, 32), dtype), np.full((32, 32), 0x38, np.int8),
            np.zeros((32, 1), np.int32), np.full(32, -1, dtype)]
    for program in (text, result.text):
        out, = reference.evaluate(reference.parse(program), data, evaluate_bound=evaluator([design]))
        assert exact_words(out, np.full((32, 32), 31, dtype))


def test_bound_pack_and_sign_clamp_special_words():
    import numpy as np
    from merlin.contracts.numerics.tile_functions import evaluate
    from merlin.verification import reference

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    words = np.array([1, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0xffc1, 0x3f80], np.uint16)
    x = words.view(reference.storage_dtype("bf16"))
    codes, exponent = evaluate(design, "vpu_quantize_static", [x], -127)
    assert codes.view(np.uint8).tolist() == [0, 0, 126, 254, 0, 0, 126]
    assert exponent.dtype == np.int32 and exponent.item() == -127
    out, = evaluate(design, "vpu_relu", [x], None)
    assert out.view(np.uint16).tolist() == [1, 0, 0x7f80, 0, 0x7fc1, 0, 0x3f80]


def test_escaping_exponent_disallows_chain(packed_product):
    from xdsl.dialects import func
    from merlin.compiler.placement import place

    design, text, recipes = packed_product
    function = ir.entry_function(ir.parse(text))
    block = function.body.block
    pack, _, relu, ret = block.ops
    block.erase_op(ret)
    block.add_op(func.ReturnOp(relu.results[0], pack.results[1]))
    function.update_function_type()
    placement = place(ir.print_generic(function.parent_op()), [design],
                      {"automatic": {"fusion": {"prefer": ["chain"]}}}, tile_recipe=recipes)
    assert not placement.regions
    assert len(placement.search["alternatives"]) == 3


@pytest.mark.parametrize("chain", [False, True])
def test_dispatch_trials_verify_bound_tiles(packed_product, chain, monkeypatch, tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from merlin.compiler.normalize import normalize
    from merlin.compiler.pipeline import _dispatch_benchmark
    from merlin.compiler.placement import place
    from merlin.verification import reference
    from merlin.verification.tile import evaluator

    design, text, recipes = packed_product
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    normalized = normalize(prepared)
    bf = reference.storage_dtype("bf16")
    args = [np.ones((32, 32), bf), np.full((32, 32), 0x38, np.int8), np.zeros((32, 1), np.int32), np.full(32, -1, bf)]
    golden = SimpleNamespace(arguments=args, goldens=[np.full((32, 32), 31, bf)])
    monkeypatch.setattr("merlin.verification.numerical.load_program", lambda *a, **kw: golden)
    monkeypatch.setattr("merlin.compiler.normalize.check._arguments", lambda *a: args)
    runner = SimpleNamespace(budget=2, repeats=1, measure=lambda *args: args[3])
    measure, _, _ = _dispatch_benchmark(runner, SimpleNamespace(path=tmp_path), prepared, normalized,
                                        normalized.text, {}, None, designs=[design], tile_recipe=recipes,
                                        evaluate_bound=evaluator([design]))
    plan = {"automatic": {"fusion": {"prefer": ["chain"] if chain else []}}}
    candidate = place(normalized.text, [design], plan, tile_recipe=recipes)
    trial = measure(candidate)
    assert trial.count('"merlin_iface.dispatch"') == int(chain)
    assert trial.count('"merlin_iface.tile"') == 3


@pytest.mark.parametrize("columns", [32, 64])
def test_chain_can_exit_at_a_scaled_product(packed_product, columns):
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region
    from merlin.compiler.interface.tiles import tile_op
    from merlin.compiler.placement import place

    design, _, _ = packed_product
    bf = builtin.TensorType(builtin.bf16, (32, 32))
    types = [bf, builtin.TensorType(builtin.i8, (columns, 32)), builtin.TensorType(builtin.i32, (columns, 1)),
             builtin.TensorType(builtin.bf16, (columns,))]
    block = Block(arg_types=types)
    mapping = "mxu1_scaled_bias" if columns == 32 else "mxu1_scaled_bias_wide"
    pack = tile_op(design, "vpu_quantize_static", block.args[:1], exponent=-1, source=True)
    product = tile_op(design, mapping, [*pack.results, *block.args[1:]], source=True)
    block.add_ops([pack, product, func.ReturnOp(product.results[0])])
    module = builtin.ModuleOp([func.FuncOp("forward", (types, [product.results[0].type]), Region(block))])
    recipes = [reference_recipe(design, key) for key in ("vpu_quantize_static", mapping)]
    placement = place(ir.print_generic(module), [design], {"automatic": {"fusion": {"prefer": ["chain"]}}},
                      tile_recipe=recipes)
    assert len(placement.regions) == 1
    assert placement.regions[0][1]["parameters"]["chain"] == ["vpu_quantize_static", mapping]


@pytest.mark.parametrize("disconnected", [True, False])
def test_reject_edited_chain_body(packed_product, disconnected):
    from merlin.compiler.interface.tiles import tile_op

    design, text, recipes = packed_product
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["chain"]}}}}
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    module = ir.parse(lower_prepared(prepared, [design], plan, tile_recipe=recipes).text)
    dispatch, _ = ir.entry_function(module).body.block.ops
    body = dispatch.regions[0].block
    _, linear, relu, end = body.ops
    if disconnected:
        relu.operands = [body.args[0]]
        error = "disconnected tile chain"
    else:
        extra = tile_op(design, "vpu_relu", relu.results)
        body.insert_op_before(extra, end)
        end.operands = list(extra.results)
        sites = dispatch.attributes["sites"]
        dispatch.attributes["sites"] = type(sites)([*sites, StringAttr("extra")])
        error = "undeclared or disconnected tile chain"
    module.verify()
    with pytest.raises(InterfaceError, match=error):
        verify(module, [design])


def test_independent_projections_preserve_exits_and_edges(projection_product):
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import tile_op

    design, text, recipes = projection_product
    module = ir.parse(text)
    function = ir.entry_function(module)
    block = function.body.block
    for op in reversed(list(block.ops)):
        block.erase_op(op)
    outputs = []
    for exponent in range(-2, 3):
        pack = tile_op(design, "vpu_quantize_static", block.args[:1], exponent=exponent, source=True)
        product = tile_op(design, "mxu1_scaled_bias", [*pack.results, *block.args[1:]], source=True)
        block.add_ops((pack, product))
        outputs.extend(product.results)
    block.add_op(func.ReturnOp(*reversed(outputs)))
    function.update_function_type()
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))

    def lower(**options):
        plan = {"schema": "merlin.plan", "placement": {"automatic": options}}
        return lower_prepared(prepared, [design], plan, tile_recipe=recipes)

    baseline = lower()
    placed = lower(fusion={"prefer": ["chain"]})
    search = placed.dispatch_search
    assert len(search["selected"]) == 1
    assert search["selected_edges"] == baseline.dispatch_search["selected_edges"]
    assert len(search["selected_edges"]) == 10
    assert lower(selections={search["program_key"]: search["selected"]}).text == placed.text
    result = ir.parse(placed.text)
    dispatch, ret = ir.entry_function(result).body.block.ops
    assert len(dispatch.operands) == 4 and len(dispatch.results) == 5
    assert tuple(ret.operands) == tuple(reversed(dispatch.results))
    assert verify(result, [design])["dispatches"] == {design.name: 1}
    with pytest.raises(InterfaceError, match="disconnected"):
        verify(result)
    end = dispatch.regions[0].block.last_op
    end.operands = tuple(reversed(end.operands))
    with pytest.raises(InterfaceError, match="definition order"):
        verify(result, [design])


def test_branch_requires_declared_shared_operand(projection_product):
    from xdsl.dialects import func
    from merlin.compiler.discovery.tile_chain import tile_chains
    from merlin.compiler.interface.tiles import tile_op

    design, text, _ = projection_product
    block = ir.entry_function(ir.parse(text)).body.block
    pack, linear, relu, ret = block.ops
    block.erase_op(ret)
    block.erase_op(relu)
    second = tile_op(design, "vpu_quantize_static", block.args[:1], exponent=-2, source=True)
    product = tile_op(design, "mxu1_scaled_bias", [*second.results, *block.args[1:]], source=True)
    block.add_ops((second, product, func.ReturnOp(linear.results[0], product.results[0])))
    ops = list(block.ops)
    bound = {i: {k: op.attributes[k].data for k in ("unit", "mapping")} for i, op in enumerate(ops[:-1])}

    def groups():
        return [row["ops"] for row in tile_chains(design, ops, bound)]

    assert [0, 1, 2, 3] in groups()
    second.operands = [linear.results[0]]
    assert groups() == [[0, 1], [2, 3]]
    second.operands = pack.operands
    rules = design.software["tile_chains"]
    del rules["shared_input"]
    assert groups() == [[0, 1], [2, 3]]
    rules["shared_input"] = ["vpu_relu"]
    with pytest.raises(ValueError, match="tile chains"):
        design.validate()


def test_packed_gelu_chain_keeps_both_scale_edges(tmp_path):
    import subprocess
    import sys
    from xdsl.dialects import builtin, func
    from xdsl.ir import Block, Region
    from merlin.compiler.interface.tiles import tile_op

    example = Path(__file__).resolve().parents[4] / "examples/designs/atlas/experiments/gelu_chain.py"
    subprocess.run([sys.executable, example, tmp_path / "spec"], check=True)
    design = load_design(tmp_path / "spec")
    bf = builtin.TensorType(builtin.bf16, (32, 32))
    types = [bf] + [builtin.TensorType(builtin.i8, (32, 32)), builtin.TensorType(builtin.i32, (32, 1)),
                    builtin.TensorType(builtin.bf16, (32,))] * 2
    block = Block(arg_types=types)
    pack, product = "vpu_quantize_static", "mxu1_scaled_bias"
    names = [pack, product, "vpu_gelu_tanh", pack, product]
    values = block.args[:1]
    for name, extra in zip(names, [[], block.args[1:4], [], [], block.args[4:]], strict=True):
        op = tile_op(design, name, [*values, *extra], exponent=0 if name == pack else None, source=True)
        block.add_op(op)
        values = op.results
    block.add_op(func.ReturnOp(*values))
    module = builtin.ModuleOp([func.FuncOp("forward", (types, [bf]), Region(block))])
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["chain"]}}}}
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    recipes = [reference_recipe(design, key) for key in dict.fromkeys(names)]
    result = lower_prepared(prepared, [design], plan, tile_recipe=recipes)
    assert result.text.count('"merlin_iface.dispatch"') == 1
    assert [e["value"] for e in result.dispatch_search["selected_edges"]] == [
        "op:0:0", "op:0:1", "op:1:0", "op:2:0", "op:3:0", "op:3:1"]
    dispatch, _ = ir.entry_function(ir.parse(result.text)).body.block.ops
    *members, end = dispatch.regions[0].block.ops
    assert [m.attributes["mapping"].data for m in members] == names
    assert tuple(end.operands) == tuple(members[-1].results)


@pytest.mark.parametrize("live", [False, True])
def test_projection_join_preserves_edges_and_live_results(tmp_path, live):
    import subprocess
    import sys
    from xdsl.dialects import func
    import numpy as np
    from merlin.compiler.interface.tiles import tile_op
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    example = Path(__file__).resolve().parents[4] / "examples/designs/atlas/experiments/join.py"
    subprocess.run([sys.executable, example, tmp_path / "spec"], check=True)
    design, text, recipes = _packed_product(load_design(tmp_path / "spec"))
    module = ir.parse(text)
    function = ir.entry_function(module)
    block = function.body.block
    pack, left, relu, ret = block.ops
    block.erase_op(ret)
    block.erase_op(relu)
    second = tile_op(design, "vpu_quantize_static", pack.operands, exponent=2, source=True)
    right = tile_op(design, "mxu1_scaled_bias", [*second.results, *block.args[1:]], source=True)
    join = tile_op(design, "vpu_mul", [*right.results, *left.results], source=True)
    block.add_ops([second, right, join, func.ReturnOp(*join.results, *(left.results if live else []))])
    function.update_function_type()
    recipes.append(reference_recipe(design, "vpu_mul"))
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))

    def lower(supports=None, **options):
        plan = {"schema": "merlin.plan", "placement": {"automatic": options}}
        return lower_prepared(prepared, [design], plan, tile_recipe=recipes, supports_region=supports)

    placed = lower(fusion={"prefer": ["chain"]})
    search = placed.dispatch_search
    assert len(search["selected"]) == 1
    assert [e["value"] for e in search["selected_edges"]] == [
        "op:0:0", "op:0:1", "op:2:0", "op:2:1", "op:3:0", "op:1:0"]
    assert lower(selections={search["program_key"]: search["selected"]}).text == placed.text
    split = lower(lambda r: len(r["ops"]) < 5, fusion={"prefer": ["chain"]})
    assert len(split.dispatch_search["selected"]) == 2
    assert len(split.dispatch_search["selected_edges"]) == 6
    result = ir.parse(placed.text)
    dispatch, ret = ir.entry_function(result).body.block.ops
    assert tuple(ret.operands) == tuple(reversed(dispatch.results))
    assert verify(result, [design])["dispatches"] == {design.name: 1}
    _, a, _, b, mul, end = dispatch.regions[0].block.ops
    assert list(end.operands) == ([*a.results, *mul.results] if live else list(mul.results))
    dtype = reference.storage_dtype("bf16")
    data = [np.full((32, 32), 1 / 32, dtype), np.full((32, 32), 0x38, np.int8),
            np.zeros((32, 1), np.int32), np.full(32, 2, dtype)]
    outputs = reference.evaluate(reference.parse(placed.text), data, evaluate_bound=evaluator([design]))
    for out, expected in zip(outputs, [6, 3] if live else [6], strict=True):
        assert exact_words(out, np.full((32, 32), expected, dtype))
    assert tuple(mul.operands) == (*b.results, *a.results)
    mul.operands = [*b.results, *b.results]
    with pytest.raises(InterfaceError, match="disconnected"):
        verify(result, [design])
    design.software["tile_chains"]["joins"]["vpu_mul"] = "absent"
    with pytest.raises(ValueError, match="tile chains"):
        design.validate()


@pytest.mark.parametrize("conflict", ["starts", "successor", "predecessor"])
def test_join_cannot_also_be_an_ordinary_transition(conflict):
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    rules = design.software["tile_chains"]
    rules["joins"] = {"feature_mul": "mxu1_scaled_bias"}
    if conflict != "successor":
        for name in ("rms_norm", "softmax", "softmax_rne"):
            del rules["next"][name]
        if conflict == "starts":
            rules["starts"].append("feature_mul")
        else:
            rules["next"]["feature_mul"] = ["vpu_relu"]
    with pytest.raises(ValueError, match="join"):
        design.validate()


@pytest.mark.parametrize("interface", [False, True])
def test_program_only_join_cannot_start_another_projection(tmp_path, interface):
    import subprocess
    import sys
    from xdsl.dialects import func
    from merlin.compiler.discovery.tile_chain import tile_chains
    from merlin.compiler.interface.materialize import _chain, stamp
    from merlin.compiler.interface.tiles import tile_op

    example = Path(__file__).resolve().parents[4] / "examples/designs/atlas/experiments/join.py"
    subprocess.run([sys.executable, example, tmp_path / "spec"], check=True)
    design = load_design(tmp_path / "spec")
    design.software["tile_chains"]["program_only"].append("vpu_quantize_static")
    design.validate()
    _, text, _ = _packed_product(design)
    module = ir.parse(text)
    function = ir.entry_function(module)
    block = function.body.block
    for op in reversed(list(block.ops)):
        block.erase_op(op)

    def project(exponent):
        pack = tile_op(design, "vpu_quantize_static", block.args[:1], exponent=exponent)
        linear = tile_op(design, "mxu1_scaled_bias", [*pack.results, *block.args[1:]])
        block.add_ops([pack, linear])
        return linear.results[0]

    left, right = project(-1), project(2)
    join = tile_op(design, "vpu_mul", [right, left])
    block.add_op(join)
    if not interface:
        def discover():
            ops = list(block.ops)
            bound = {i: {k: op.attributes[k].data for k in ("unit", "mapping")} for i, op in enumerate(ops[:-1])}
            return [row["ops"] for row in tile_chains(design, ops, bound)]

        block.add_op(func.ReturnOp(left, *join.results))
        assert discover() == [list(range(5))]
        block.erase_op(block.last_op)
        block.add_op(func.ReturnOp(left, *join.results, project(0)))
        assert discover() == []
        return

    outputs = [left, *join.results, project(0)]
    members = list(block.ops)
    dispatch = _chain(design.name, [f"op{i}" for i in range(len(members))], members, outputs, {})
    for op in reversed(members):
        block.erase_op(op)
    block.add_ops([dispatch, func.ReturnOp(*dispatch.results)])
    function.update_function_type()
    stamp(module, "forward", {design.name: design.sha256})
    module.verify()
    with pytest.raises(InterfaceError, match="undeclared or disconnected tile chain"):
        verify(module, [design])
