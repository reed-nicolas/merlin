"""Static moves into tiles are one placed call that copies every element unchanged."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface.moves import trace
from merlin.compiler.placement import outlined
from merlin.compiler.pipeline import lower_prepared
from merlin.contracts import load_design
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import forms
from merlin.verification.reference import evaluate, storage_dtype

ATLAS = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
T = "tensor<{}xf8E4M3FN>".format


@pytest.fixture
def design():
    base = load_design(ATLAS)
    row = base.software["move_mappings"]["gather"] | {"tile": [4, 4]}
    return replace(base, software=base.software | {"move_mappings": {"gather": row}})


def windows(offset=1, stride=2, fill="0.0", turn=True):
    """Two 5 by 5 planes, padded, and their nine 3 by 3 windows as rows of 18, in 15 tiles of 4 by 4."""
    turned = f"""%order = tensor.empty() : {T("9x18")}
      %matrix = linalg.transpose ins(%columns : {T("18x9")}) outs(%order : {T("9x18")}) permutation = [1, 0]"""
    patches = f"""%seed = tensor.empty() : {T("1x2x3x3x3x3")}
      %patches = linalg.generic {{indexing_maps = [
          affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d4 * {stride} + d2, d5 * {stride} + d3)>,
          affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>],
          iterator_types = ["parallel", "parallel", "parallel", "parallel", "parallel", "parallel"]}}
          ins(%image : {T("1x2x7x7")}) outs(%seed : {T("1x2x3x3x3x3")}) {{
        ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
          linalg.yield %code : f8E4M3FN
      }} -> {T("1x2x3x3x3x3")}
      %columns = tensor.collapse_shape %patches [[0, 1, 2, 3], [4, 5]] : {T("1x2x3x3x3x3")} into {T("18x9")}"""
    if not turn:  # Rows of the source alone.
        patches = ""
        turned = f"""%rows = tensor.collapse_shape %both [[0, 1, 2], [3]] : {T("1x2x5x5")} into {T("10x5")}
      %most = tensor.extract_slice %rows[0, 0] [9, 5] [1, 1] : {T("10x5")} to {T("9x5")}
      %wide = tensor.splat %zero : {T("9x18")}
      %matrix = tensor.insert_slice %most into %wide[0, 0] [9, 5] [1, 1] : {T("9x5")} into {T("9x18")}"""
    names = [f"%tile{i}" for i in range(15)]
    tiles = "\n      ".join(f"{name} = tensor.extract_slice %padded[{i // 5 * 4}, {i % 5 * 4}] [4, 4] [1, 1] : "
                            f"{T('12x20')} to {T('4x4')}" for i, name in enumerate(names))
    results = ", ".join([T("4x4")] * 15)
    return FrontendProgram.from_prepared_ir("windows", ir.print_generic(ir.parse(f"""
    func.func @forward(%a: {T("1x1x5x5")}, %b: {T("1x1x5x5")}) -> ({results}) {{
      %zero = arith.constant {fill} : f8E4M3FN
      %both = tensor.concat dim(1) %a, %b : ({T("1x1x5x5")}, {T("1x1x5x5")}) -> {T("1x2x5x5")}
      %border = tensor.splat %zero : {T("1x2x7x7")}
      %image = tensor.insert_slice %both into %border[0, 0, {offset}, {offset}] [1, 2, 5, 5] [1, 1, 1, 1] :
          {T("1x2x5x5")} into {T("1x2x7x7")}
      {patches}
      {turned}
      %blank = tensor.splat %zero : {T("12x20")}
      %padded = tensor.insert_slice %matrix into %blank[0, 0] [9, 18] [1, 1] : {T("9x18")} into {T("12x20")}
      {tiles}
      return {", ".join(names)} : {results}
    }}""")))


def lower(source, design, accepts=("dispatch_move",)):
    capability = SimpleNamespace(accepts=accepts, dispatch_schedules=())
    return lower_prepared(source, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}}, outlined=True,
                          supports_region=lambda region: forms.supports_region(capability, region))


def test_windows_of_an_image_are_one_placed_call_that_keeps_every_code(design):
    source = windows()
    lowered = lower(source, design)
    module = ir.parse(lowered.text)
    row, = outlined.dispatches(module)
    assert row.is_move and row.mapping == "gather" and row.requires_command_proof
    assert len(row.call.operands) == 2 and len(row.call.results) == 15
    assert outlined.verify(module, [design])["host_ops"] == 0
    assert [site["kind"] for site in lowered.placement["sites"]] == ["move"]
    assert [found["form"] for found in forms.forms_of(lowered.text)] == ["dispatch_move"]
    contract, = PlacedProgram(lowered.text, design).contracts()
    assert contract["moves"]["results"] == ((4, 4),) * 15 and contract["command_proof"]

    planes = np.arange(1, 51).reshape(1, 2, 5, 5)
    image = np.pad(planes, ((0, 0), (0, 0), (1, 1), (1, 1)))
    rows = [image[0, :, y:y + 3, x:x + 3].ravel() for y in (0, 2, 4) for x in (0, 2, 4)]
    matrix = np.pad(np.array(rows), ((0, 3), (0, 2)))
    expected = [matrix[y:y + 4, x:x + 4] for y in range(0, 12, 4) for x in range(0, 20, 4)]
    assert all(np.array_equal(got, want) for got, want in zip(trace(row.block), expected, strict=True))

    codes = np.random.default_rng(3).integers(0, 256, (2, 1, 1, 5, 5), np.uint8).view(storage_dtype("f8E4M3FN"))
    for got, want in zip(evaluate(module, list(codes)), evaluate(source.module, list(codes)), strict=True):
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))


def test_the_contract_names_the_moves(design):
    digests = {PlacedProgram(lower(windows(**change), design).text, design).contracts()[0]["moves"]["sha256"]
               for change in ({}, {"offset": 0}, {"offset": 2}, {"stride": 1})}
    assert len(digests) == 4


@pytest.mark.parametrize("change", ["capability", "design", "tile", "element", "fill", "negative", "rows"])
def test_other_moves_stay_on_the_host(design, change):
    row = design.software["move_mappings"]["gather"]
    software = {"design": {}, "tile": {"gather": row | {"tile": [4, 8]}},
                "element": {"gather": row | {"formats": ["result"]}}}.get(change, {"gather": row})
    design = replace(design, software=design.software | {"move_mappings": software})
    source = windows(**{"fill": {"fill": "1.0"}, "negative": {"fill": "-0.0"}, "rows": {"turn": False}}.get(change, {}))
    lowered = lower(source, design, ("dispatch_elementwise",) if change == "capability" else ("dispatch_move",))
    assert not outlined.dispatches(ir.parse(lowered.text))


@pytest.mark.parametrize(("old", "new", "error"), [
    ("0.000000e+00 : f8E4M3FN", "1.000000e+00 : f8E4M3FN", "positive zero"),
    ("d4 * 2", "d4 * 3", "outside its source"),
    ("static_offsets = array<i64: 0, 0, 1, 1>", "static_offsets = array<i64: 0, 0, 3, 1>", "is not a static move"),
    ("static_offsets = array<i64: 0, 0, 1, 1>", "static_offsets = array<i64: 0, 0, -6, 1>", "negative or dynamic"),
])
def test_a_reloaded_move_is_checked_again(design, old, new, error):
    text = lower(windows(), design).text
    assert old in text
    with pytest.raises(ValueError, match=error):
        outlined.verify(ir.parse(text.replace(old, new)), [design])


def test_a_move_writes_every_element(design):
    module = ir.parse(lower(windows(), design).text)
    row, = outlined.dispatches(module)
    blank = next(op for op in row.block.ops if op.name == "tensor.splat" and op.results[0].type.get_shape() == (12, 20))
    empty = ir.parse(f'%e = tensor.empty() : {T("12x20")}').body.block.first_op
    empty.detach()
    Rewriter.replace_op(blank, empty)
    with pytest.raises(ValueError, match="nothing wrote"):
        outlined.verify(module, [design])


@pytest.mark.parametrize("change", [{"formats": []}, {"formats": ["fp8"]}, {"tile": [4]}, {"tile": [4, 0]},
                                    {"instructions": ["LBU", "LBU"]}, {"instructions": ["COPY"]}, {"engine": "cpu"}])
def test_a_design_declares_complete_move_mappings(design, change):
    row = design.software["move_mappings"]["gather"]
    with pytest.raises(ValueError, match="move mapping"):
        replace(design, software=design.software | {"move_mappings": {"gather": row | change}}).validate()
    with pytest.raises(ValueError, match="move mapping"):
        replace(design, software=design.software | {"move_mappings": {"relu": row}}).validate()
