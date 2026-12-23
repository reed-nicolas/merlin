"""A backend hands in static moves as one placed call, and Merlin proves that it copies every element unchanged."""

from dataclasses import replace
from functools import partial
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from xdsl.dialects import arith, func, tensor
from xdsl.dialects.builtin import Float8E4M3FNType, StringAttr, TensorType, bf16
from xdsl.ir import Region
from xdsl.rewriter import Rewriter

from merlin.compiler.frontend import FrontendProgram, FrontendRefusal, ir
from merlin.compiler.frontend.prepare import prepare_program
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.moves import trace
from merlin.compiler.interface.tiles import verified_contract_values
from merlin.compiler.interface.unary import emit
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.oot.grading import probe
from merlin.oot.placement import PlacedProgram
from merlin.oot.repository import forms
from merlin.verification.reference import evaluate, storage_dtype

ATLAS = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"
TILE = TensorType(Float8E4M3FNType(), (32, 32))
# The second tile turned over, its columns reversed, then 40 rows of both from row 16 on, and zeros below them.
MOVES = """
    func.func @moves(%a: T32x32, %b: T32x32) -> (T32x32, T32x32) {
      %zero = arith.constant 0.0 : f8E4M3FN
      %order = tensor.empty() : T32x32
      %turned = linalg.transpose ins(%b : T32x32) outs(%order : T32x32) permutation = [1, 0]
      %seed = tensor.empty() : T32x32
      %back = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, 31 - d1)>, affine_map<(d0, d1) -> (d0, d1)>],
          iterator_types = ["parallel", "parallel"]} ins(%turned : T32x32) outs(%seed : T32x32) {
        ^bb0(%code: f8E4M3FN, %unused: f8E4M3FN):
          linalg.yield %code : f8E4M3FN
      } -> T32x32
      %both = tensor.concat dim(0) %a, %back : (T32x32, T32x32) -> T64x32
      %some = tensor.extract_slice %both[16, 0] [40, 32] [1, 1] : T64x32 to T40x32
      %blank = tensor.splat %zero : T64x32
      %full = tensor.insert_slice %some into %blank[0, 0] [40, 32] [1, 1] : T40x32 into T64x32
      %one = tensor.extract_slice %full[0, 0] [32, 32] [1, 1] : T64x32 to T32x32
      %two = tensor.extract_slice %full[32, 0] [32, 32] [1, 1] : T64x32 to T32x32
      return %one, %two : T32x32, T32x32
    }"""


def parsed(text=MOVES):
    return ir.parse(text.replace("T32x32", "tensor<32x32xf8E4M3FN>").replace("T40x32", "tensor<40x32xf8E4M3FN>")
                    .replace("T64x32", "tensor<64x32xf8E4M3FN>"))


def capture(design, *, kind="move", mapping="gather"):
    """A program that turns a tile on a lane of its own, and then reads it through the moves."""
    body = parsed().body.block.first_op.body
    module = ir.parse("builtin.module {}")
    entry = func.FuncOp("forward", ([TILE, TILE], [TILE, TILE]))
    module.body.block.add_op(entry)
    empty, lane = emit(entry.args[0], "transpose_e4m3")
    call = outlined.insert_boundary(module, [lane.results[0], entry.args[1]], Region(body.detach_block(0)), design.name,
                                    mapping, kind, ["windows"])
    entry.body.block.add_ops([empty, lane, call, func.ReturnOp(*call.results)])
    outlined.stamp(module, {design.name: design.sha256})
    return module


@pytest.fixture(scope="module")
def design():
    return load_design(ATLAS)


def test_a_region_of_the_backend_stays_one_proved_call(design):
    module = capture(design)
    source = FrontendProgram.from_prepared_ir("moves", ir.print_generic(module))
    capability = SimpleNamespace(accepts=("dispatch_move", "dispatch_elementwise"), dispatch_schedules=())
    lowered = lower_prepared(source, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}}, outlined=True,
                             supports_region=lambda region: forms.supports_region(capability, region))
    placed = ir.parse(lowered.text)
    lane, moves = outlined.dispatches(placed)
    assert lane.is_elementwise and moves.is_move and moves.requires_command_proof
    assert outlined.verify(placed, [design])["host_ops"] == 0
    assert [row["form"] for row in forms.forms_of(lowered.text)] == ["dispatch_elementwise", "dispatch_move"]
    contract = PlacedProgram(lowered.text, design).contracts()[1]
    assert contract["sites"] == ("windows",) and contract["command_proof"]
    # The record counts the call, and names who placed it and what it copies.
    record = lowered.placement
    site = next(row for row in record["sites"] if row["kind"] == "move")
    assert record["dispatches"] == record["sites_by_placement"][design.name] == 2
    assert site["why"] == "handed in by the backend" and site["placed"] == design.name
    assert site["alternatives"][0]["parameters"]["moves"]["sha256"] == contract["moves"]["sha256"]

    numbers = np.arange(1, 2049).reshape(2, 32, 32)
    rows = np.concatenate([numbers[0], numbers[1].T[:, ::-1]])[16:56]
    assert np.array_equal(np.concatenate(trace(moves.block)), np.pad(rows, ((0, 24), (0, 0))))
    codes = list(np.random.default_rng(3).integers(0, 256, (2, 32, 32), np.uint8).view(storage_dtype("f8E4M3FN")))
    for got, want in zip(evaluate(placed, codes), evaluate(module, codes), strict=True):
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))


def admit(module, design, tmp_path, proof=True):
    from merlin.infra.artifacts import text_sha256

    text = ir.print_generic(module)
    (tmp_path / "model.mlir").write_text(text)
    program = SimpleNamespace(name="forward", entry="forward", mlir_path=tmp_path / "model.mlir",
                              record={"census": {"integer_contractions": 0}}, file_sha256=lambda name: text_sha256(text))
    program.arguments, program.results = ([SimpleNamespace(
        index=n, name=str(n), kind="input", tensor=SimpleNamespace(dtype="f8E4M3FN", shape=(32, 32)))
        for n in range(2)] for _ in range(2))
    values = partial(verified_contract_values, designs=[design], recipe=None) if proof else None
    return prepare_program(program, "as_authored", elements=frozenset({"f8E4M3FN"}), verify_tiles=values)


def other(module, change):
    """Change the call that a backend handed in, or its function."""
    function, = (op for op in module.ops if outlined.PLACEMENT in op.attributes)
    call = next(op for op in ir.entry_function(module).walk() if isinstance(op, func.CallOp))
    block = function.body.block
    if change == "no attribute":
        del function.attributes[outlined.PLACEMENT]
    elif change == "public":
        function.properties.pop("sym_visibility")
    elif change == "recursion":
        block.insert_op_before(func.CallOp(function.sym_name.data, block.args, [TILE, TILE]), block.last_op)
    elif change == "unknown":
        extern = func.FuncOp.external("helper", [TILE], [TILE])
        module.body.block.add_op(extern)
        again = func.CallOp("helper", [call.results[0]], [TILE])
        entry = ir.entry_function(module).body.block
        entry.insert_op_before(again, entry.last_op)
    elif change == "body":
        value = block.last_op.operands[0]
        double = ir.parse("""func.func @f(%x: tensor<32x32xf8E4M3FN>) -> tensor<32x32xf8E4M3FN> {
            %y = arith.addf %x, %x : tensor<32x32xf8E4M3FN>  return %y : tensor<32x32xf8E4M3FN> }"""
                          ).body.block.first_op.body.block.first_op.clone()
        double.operands = [value, value]
        block.insert_op_before(double, block.last_op)
        block.last_op.operands[0] = double.results[0]
    elif change == "pin":
        outlined.stamp(module, {"atlas": "0" * 64})
    return module


def test_intake_admits_only_a_proved_call(design, tmp_path):
    assert admit(capture(design), design, tmp_path)
    with pytest.raises(FrontendRefusal, match="C02"):  # An intake without the designs proves nothing.
        admit(capture(design), design, tmp_path, proof=False)


@pytest.mark.parametrize(("change", "error"), [
    ("no attribute", "expected one function"), ("public", "private"), ("unknown", "C02"),
    ("recursion", "call site or checked SCF scope"), ("body", "arith.addf is not a static move"),
    ("pin", "does not match the selected designs"),
])
def test_intake_refuses_any_other_call(design, tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        admit(other(capture(design), change), design, tmp_path)


@pytest.mark.parametrize(("change", "error"), [
    ({"kind": "elementwise"}, "hands in only static moves"), ({"kind": "tile"}, "hands in only static moves"),
    ({"kind": "copy"}, "hands in only static moves"), ({"mapping": "relu"}, "declared move mapping"),
])
def test_intake_refuses_another_form(design, tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        admit(capture(design, **change), design, tmp_path)


@pytest.mark.parametrize(("row", "error"), [({"tile": [32, 16]}, "complete tiles"),
                                            ({"formats": ["result"]}, "element type")])
def test_the_moves_fit_their_design_row(design, row, error):
    rows = {"gather": design.software["move_mappings"]["gather"] | row}
    design = replace(design, software=design.software | {"move_mappings": rows})
    with pytest.raises(InterfaceError, match=error):
        outlined.handed_in(capture(design), [design])


@pytest.mark.parametrize(("old", "new", "error"), [
    ("constant 0.0", "constant 1.0", "positive zero"), ("constant 0.0", "constant -0.0", "positive zero"),
    ("31 - d1", "32 - d1", "outside its source"), ("%full[32, 0]", "%full[40, 0]", "is not a static move"),
    ("%full[32, 0]", "%full[-1, 0]", "negative or dynamic"),
    ("tensor.splat %zero : T64x32", "tensor.empty() : T64x32", "nothing wrote"),
])
def test_moves_copy_elements_or_write_zeros(old, new, error):
    assert old in MOVES
    with pytest.raises(InterfaceError, match=error):
        trace(parsed(MOVES.replace(old, new)).body.block.first_op.body.block)


def test_a_named_transpose_cannot_hide_arithmetic():
    block = parsed().body.block.first_op.body.block
    turned = next(op for op in block.ops if op.name == "linalg.transpose").regions[0].block
    double = arith.AddfOp(turned.args[0], turned.args[0])
    Rewriter.replace_op(turned.last_op, type(turned.last_op)(double.result))
    turned.insert_op_before(double, turned.last_op)
    with pytest.raises(InterfaceError, match="linalg.transpose is not a static move"):
        trace(block)


def test_every_port_has_the_element_type_of_the_moves():
    block = parsed().body.block.first_op.body.block
    zero = arith.ConstantOp(ir.parse("%z = arith.constant dense<0.0> : tensor<32x32xbf16>").body.block.first_op.value)
    block.insert_op_before(zero, block.last_op)
    block.last_op.operands = [block.last_op.operands[0], zero.result]
    assert zero.result.type == TensorType(bf16, (32, 32))
    with pytest.raises(InterfaceError, match="one element type"):
        trace(block)


def test_the_numbers_of_the_elements_fit_their_digest():
    text = """func.func @f(%a: tensor<{0}x32xf8E4M3FN>) -> tensor<32x32xf8E4M3FN> {{
        %t = tensor.extract_slice %a[0, 0] [32, 32] [1, 1] : tensor<{0}x32xf8E4M3FN> to tensor<32x32xf8E4M3FN>
        return %t : tensor<32x32xf8E4M3FN> }}"""
    with pytest.raises(InterfaceError, match="four bytes"):
        trace(ir.parse(text.format(1 << 26)).body.block.first_op.body.block)


def test_a_probe_draws_every_move_mapping(design):
    arm, = probe.draw(1, 3, kinds=("dispatch_move",), unit=design.name, design=ATLAS,
                      manifest=SimpleNamespace(outlined_dispatches=True))
    row, = outlined.dispatches(ir.parse(arm.text))
    assert np.array_equal(trace(row.block)[0], np.arange(1, 2049).reshape(64, 32)[16:48])
    assert forms.forms_of(arm.text)[0]["form"] == "dispatch_move" and json.dumps(arm.describe())


@pytest.mark.parametrize("change", [{"formats": []}, {"formats": ["fp8"]}, {"tile": [4]}, {"tile": [4, 0]},
                                    {"instructions": ["LBU", "LBU"]}, {"instructions": ["COPY"]}, {"engine": "cpu"}])
def test_a_design_declares_complete_move_mappings(design, change):
    row = design.software["move_mappings"]["gather"]
    with pytest.raises(ValueError, match="move mapping"):
        replace(design, software=design.software | {"move_mappings": {"gather": row | change}}).validate()
    with pytest.raises(ValueError, match="move mapping"):
        replace(design, software=design.software | {"move_mappings": {"relu": row}}).validate()
