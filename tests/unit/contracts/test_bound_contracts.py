"""Bound quantizers and scaled tiles: pinned like a bound tile, both quantizer results, and the restored readout."""

import copy
import dataclasses
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.materialize import stamp
from merlin.compiler.interface.tiles import SCALED, TILE, contract_digest, materialize_tiles
from merlin.contracts import load_design, signed, unsigned
from merlin.contracts.model import Design
from merlin.verification.reference import ReferenceError
from merlin.verification.tile import evaluator

ROOT = Path(__file__).resolve().parents[3]
MATRIX, QUANTIZE = "mxu1_matmul", "quantize_static"


def _design(*, bias_add="binary32_nearest_even"):
    """The matrix example plus a static quantizer and the operand scales of its scaled product."""
    design = load_design(ROOT / "examples/designs/atlas/spec")
    software, numerics = copy.deepcopy(design.software), copy.deepcopy(design.numerics)
    numerics["formats"].update(code=unsigned(8), exponent=signed(32))
    numerics.setdefault("maps", {})["static"] = {"inputs": ["result"], "results": ["operand", "code"], "policy": {
        "model": {"engine": "static_fp8_quantize", "version": 1},
        "operand_scale": {"codec": "E8M0", "elements": 1024, "bias": 127, "nonfinite_code": 255,
                          "encode": "fixed per call", "decode": "2**(code - bias), for codes 0 through 254"},
        "input_scale_direction": "divide",
        "codes": {"format": "fp8.e4m3.raw", "rounding": "rne", "finite_max": 448,
                  "subnormal": "flush_to_positive_zero", "nan": "positive_zero", "infinity": "saturate"}}}
    from merlin.contracts.isa.policy import forbidden

    memory = software["mappings"][MATRIX]["operand_storage"]
    load, store = [i["id"] for i in design.isa["instructions"] if i["id"] not in forbidden(design)][:2]
    software["mappings"][QUANTIZE] = {
        "operation": "map", "tile": [32, 32], "arithmetic": "static", "operand_storage": memory,
        "result_storage": memory, "stages": [{"role": "load", "instruction": load, "controls": []},
                                             {"role": "store", "instruction": store, "controls": []}]}
    reduction = numerics["reductions"][software["mappings"][MATRIX]["reduction"]]["policy"]
    reduction["scale"] = {**reduction["scale"], "bias_add": bias_add, "operands": {
        "lhs": {"format": "code", "codec": "E8M0", "bias": 127, "elements": 1024},
        "rhs": {"format": "exponent", "codec": "exponent", "elements": 32}}}
    return Design(**{**{f.name: getattr(design, f.name) for f in dataclasses.fields(design)},
                     "software": software, "numerics": numerics})


def _pins(design, mapping, changed):
    pins = {"unit": design.name, "mapping": mapping, "design_sha256": design.sha256,
            "contract_sha256": contract_digest(design, mapping), **changed}
    return ", ".join(f'{key} = "{value}"' for key, value in pins.items())


def _program(design, *, quantize=None, scaled=None, configuration="{scale_code = 120 : i64}",
             rhs_scale="tensor<32x1xi32>", bias=True):
    tile = "tensor<32x32xbf16>"
    operands = "%c, %s, %w, %e, %b" if bias else "%c, %s, %w, %e"
    types = f"{rhs_scale}, tensor<32xbf16>" if bias else rhs_scale
    configured = f", configuration = {configuration}" if configuration else ""
    return ir.parse(f"""
func.func @main(%x: {tile}, %w: tensor<32x32xf8E4M3FN>, %e: {rhs_scale}, %b: tensor<32xbf16>) -> {tile} {{
  %c, %s = "m2m_contract.quantize"(%x) {{{_pins(design, QUANTIZE, quantize or {})}{configured}}}
      : ({tile}) -> (tensor<32x32xf8E4M3FN>, tensor<1x1xui8>)
  %y = "m2m_contract.scaled_tile"({operands}) {{{_pins(design, MATRIX, scaled or {})}}}
      : (tensor<32x32xf8E4M3FN>, tensor<1x1xui8>, tensor<32x32xf8E4M3FN>, {types}) -> {tile}
  func.return %y : {tile}
}}
""")


def _inputs(exponents):
    x = np.zeros((32, 32), ml_dtypes.bfloat16)
    x[:, 0] = 2.0 ** -7
    x[:, 1] = 3 * 2.0 ** -7
    w = np.zeros((32, 32), np.uint8)
    w[:, 0] = 0x38  # 1.0
    w[:, 1] = 0x40  # 2.0
    return x, w, np.asarray(exponents, np.int32).reshape(32, 1), np.full(32, 3 * 2.0 ** -9, ml_dtypes.bfloat16)


def _run(design, module, x, w, e, b):
    function = next(op for op in module.walk() if op.name == "func.func")
    arrays = (x, w.view(ml_dtypes.float8_e4m3fn), e, b)
    env = {id(value): array for value, array in zip(function.body.block.args, arrays, strict=True)}
    run = evaluator([design])
    ops = [op for op in module.walk() if ir.op_name(op) in (TILE, SCALED)]
    for op in ops:
        env.update({id(value): array for value, array in zip(op.results, run(op, env), strict=True)})
    return [env[id(value)] for op in ops for value in op.results]


def test_bound_quantizer_materializes_with_both_results_feeding_a_scaled_tile():
    design = _design()
    module = _program(design)
    assert [b["mapping"] for b in materialize_tiles(module, [design], None)] == [QUANTIZE, MATRIX]
    quantize, scaled = [op for op in module.walk() if ir.op_name(op) in (TILE, SCALED)]
    assert ir.op_name(quantize) == TILE and len(quantize.results) == 2 and ir.op_name(scaled) == SCALED
    assert list(scaled.operands)[:2] == list(quantize.results)
    assert quantize.attributes["configuration"].data["scale_code"].value.data == 120
    stamp(module, "main", {design.name: design.sha256})
    assert verify(module, [design])["dispatches"] == {design.name: 2}

    exponents = 7 + np.arange(32) % 3
    codes, scale, y = _run(design, module, *_inputs(exponents))
    assert scale.tolist() == [[120]]
    assert codes.view(np.uint8)[:, :3].tolist() == [[0x38, 0x44, 0]] * 32
    expected = np.array([7 * 2.0 ** (int(k) - 7) + 3 * 2.0 ** -9 for k in exponents])
    assert y.view("<u2").tolist() == [expected.astype(ml_dtypes.bfloat16).view("<u2").tolist()] * 32
    assert y.view("<u2")[0, 0] == 0x40E0
    mutated = _run(design, module, *_inputs(exponents + (np.arange(32) == 5)))[2]
    assert (mutated != y).any(axis=0).tolist() == [j == 5 for j in range(32)]


def test_placement_routes_leave_bound_quantizers_and_scaled_tiles_on_their_declared_unit():
    design = _design()
    assert [b["mapping"] for b in materialize_tiles(_program(design), [design], None, routes=[])] == [QUANTIZE, MATRIX]
    with pytest.raises(InterfaceError, match="tile routes differ"):
        materialize_tiles(_program(design), [design], None, routes=[(design.name, MATRIX)])


def test_the_bias_is_added_after_restoring_and_rounded_to_nearest_even():
    design = _design()
    module = _program(design)
    materialize_tiles(module, [design], None)
    y = _run(design, module, *_inputs(np.full(32, 5)))[2]
    assert y.view("<u2").tolist() == [[0x3FE1] * 32] * 32  # 1.75 + 3 * 2**-9 rounds up, truncation is 0x3FE0


def test_a_scaled_tile_without_bias_restores_the_readout():
    design = _design()
    module = _program(design, bias=False)
    materialize_tiles(module, [design], None)
    y = _run(design, module, *_inputs(np.full(32, -3)))[2]
    assert y.astype(np.float64).tolist() == [[7 * 2.0 ** -10] * 32] * 32


@pytest.mark.parametrize("which,changed", [
    ("quantize", {"contract_sha256": "0" * 64}),
    ("quantize", {"design_sha256": "1" * 64}),
    ("scaled", {"contract_sha256": "2" * 64}),
    ("scaled", {"mapping": QUANTIZE}),
])
def test_wrong_pins_are_refused(which, changed):
    design = _design()
    with pytest.raises(InterfaceError, match="differs from the selected design"):
        materialize_tiles(_program(design, **{which: changed}), [design], None)


@pytest.mark.parametrize("program,match", [
    ({"configuration": None}, "one scale_code from 0 through 254"),
    ({"configuration": "{scale_code = 255 : i64}"}, "one scale_code from 0 through 254"),
    ({"configuration": '{scale_code = 120 : i64, rule = "nc"}'}, "one scale_code from 0 through 254"),
    ({"rhs_scale": "tensor<1x1xi32>"}, "scaled tile expects"),
])
def test_an_unbound_configuration_or_scale_is_refused(program, match):
    design = _design()
    with pytest.raises(InterfaceError, match=match):
        materialize_tiles(_program(design, **program), [design], None)


def test_restored_exponents_and_bias_rounding_are_declared():
    design = _design()
    module = _program(design)
    materialize_tiles(module, [design], None)
    with pytest.raises(ReferenceError, match="exponent sum outside"):
        _run(design, module, *_inputs(np.full(32, -127)))
    plain = _design(bias_add="truncate")
    module = _program(plain)
    materialize_tiles(module, [plain], None)
    with pytest.raises(ReferenceError, match="no supported bias addition"):
        _run(plain, module, *_inputs(np.full(32, 7)))


def _relu(result, value, init):
    return f"""
  {init} = "tensor.empty"() : () -> tensor<32x32xbf16>
  {result} = "linalg.generic"({value}, {init}) <{{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>,
      affine_map<(d0, d1) -> (d0, d1)>], iterator_types = [#linalg.iterator_type<parallel>,
      #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 1, 1>}}> ({{
  ^bb0(%in: bf16, %out: bf16):
    %zero = "arith.constant"() <{{value = 0.000000e+00 : bf16}}> : () -> bf16
    %less = "arith.cmpf"(%in, %zero) <{{predicate = 4 : i64, fastmath = #arith.fastmath<none>}}> : (bf16, bf16) -> i1
    %max = "arith.select"(%less, %zero, %in) : (i1, bf16, bf16) -> bf16
    "linalg.yield"(%max) : (bf16) -> ()
  }}) : (tensor<32x32xbf16>, tensor<32x32xbf16>) -> tensor<32x32xbf16>"""


def _prepare(tmp_path, design, *, unrelated):
    from functools import partial

    from merlin.compiler.frontend.bundle import Argument, Program, Result, TensorRef
    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.compiler.interface.tiles import verified_tile_values
    from merlin.infra.artifacts import file_sha256

    tile, pins = "tensor<32x32xbf16>", (_pins(design, QUANTIZE, {}), _pins(design, MATRIX, {}))
    returned = ("%z, %u", f"{tile}, {tile}") if unrelated else ("%z", tile)
    extra = f", %u: {tile}" if unrelated else ""
    module = ir.parse(f"""
func.func @main(%x: {tile}, %w: tensor<32x32xf8E4M3FN>, %e: tensor<32x1xi32>, %b: tensor<32xbf16>{extra})
    -> ({returned[1]}) {{
  %c, %s = "m2m_contract.quantize"(%x) {{{pins[0]}, configuration = {{scale_code = 120 : i64}}}}
      : ({tile}) -> (tensor<32x32xf8E4M3FN>, tensor<1x1xui8>)
  %y = "m2m_contract.scaled_tile"(%c, %s, %w, %e, %b) {{{pins[1]}}}
      : (tensor<32x32xf8E4M3FN>, tensor<1x1xui8>, tensor<32x32xf8E4M3FN>, tensor<32x1xi32>, tensor<32xbf16>) -> {tile}
  {_relu("%r", "%y", "%i")}
  %c2, %s2 = "m2m_contract.quantize"(%r) {{{pins[0]}, configuration = {{scale_code = 120 : i64}}}}
      : ({tile}) -> (tensor<32x32xf8E4M3FN>, tensor<1x1xui8>)
  %y2 = "m2m_contract.scaled_tile"(%c2, %s2, %w, %e, %b) {{{pins[1]}}}
      : (tensor<32x32xf8E4M3FN>, tensor<1x1xui8>, tensor<32x32xf8E4M3FN>, tensor<32x1xi32>, tensor<32xbf16>) -> {tile}
  {_relu("%z", "%y2", "%i2")}
  func.return {returned[0]} : {returned[1]}
}}
""")
    function = next(op for op in module.walk() if op.name == "func.func")

    def tensor(value):
        return TensorRef(str(value.type.element_type), value.type.get_shape(), "", "")

    model = tmp_path / "model.mlir"
    model.write_text(ir.print_generic(module))
    arguments = tuple(Argument(i, str(i), "input", tensor(v)) for i, v in enumerate(function.body.block.args))
    results = tuple(Result(i, tensor(v)) for i, v in enumerate(function.body.block.last_op.operands))
    program = Program("forward", tmp_path, "main", arguments, results, {
        "files": {"model.mlir": {"sha256": file_sha256(model)}}, "census": {"integer_contractions": 0}})
    return prepare_program(program, "as_authored", verify_tiles=partial(verified_tile_values, designs=[design],
                                                                         recipe=None))


def test_values_that_depend_on_bound_tiles_take_their_element_types(tmp_path):
    assert _prepare(tmp_path, _design(), unrelated=False)


def test_an_unrelated_value_returned_beside_a_bound_result_is_refused(tmp_path):
    from merlin.compiler.frontend import FrontendRefusal

    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        _prepare(tmp_path, _design(), unrelated=True)


def _scaled(design, lhs_code, rhs_exponent, *, result="bf16"):
    """Evaluate one source scaled tile on the codes of 7.0 per row against given scales."""
    module = ir.parse(f"""
func.func @main(%c: tensor<32x32xf8E4M3FN>, %s: tensor<1x1xui8>, %w: tensor<32x32xf8E4M3FN>,
                %e: tensor<32x1xi32>) -> tensor<32x32x{result}> {{
  %y = "m2m_contract.scaled_tile"(%c, %s, %w, %e) {{{_pins(design, MATRIX, {})}}}
      : (tensor<32x32xf8E4M3FN>, tensor<1x1xui8>, tensor<32x32xf8E4M3FN>, tensor<32x1xi32>) -> tensor<32x32x{result}>
  func.return %y : tensor<32x32x{result}>
}}
""")
    op = next(op for op in module.walk() if ir.op_name(op) == "m2m_contract.scaled_tile")
    codes = np.zeros((32, 32), np.uint8)
    codes[:, :2] = 0x38, 0x44  # 1.0, 3.0
    weights = np.zeros((32, 32), np.uint8)
    weights[:, :2] = 0x38, 0x40  # 1.0, 2.0
    arrays = (codes.view(ml_dtypes.float8_e4m3fn), np.full((1, 1), lhs_code, np.uint8),
              weights.view(ml_dtypes.float8_e4m3fn), np.full((32, 1), rhs_exponent, np.int32))
    return evaluator([design])(op, {id(v): a for v, a in zip(op.operands, arrays, strict=True)})[0]


@pytest.mark.parametrize("lhs_code,rhs_exponent,match", [
    (255, 0, "E8M0 scale code 255 has no decoded value"),
    (0, 128, r"a scale exponent outside \[-127, 127\]"),
    (127, -134, r"a scale exponent outside \[-127, 127\]"),
    (127 + 127, 1, r"exponent sum outside \[-133, 127\]"),
    (0, 127, None),
    (0, -6, "restored readout outside finite normal BF16 or zero"),
    (127 + 127, 0, "restored readout outside finite normal BF16 or zero"),
])
def test_scales_and_restored_readouts_outside_the_declared_domain_are_refused(lhs_code, rhs_exponent, match):
    design = _design()
    if match is None:
        assert _scaled(design, lhs_code, rhs_exponent).astype(np.float64)[0, 0] == 7.0
        return
    with pytest.raises(ReferenceError, match=match):
        _scaled(design, lhs_code, rhs_exponent)


def test_a_scaled_tile_with_a_readout_other_than_bf16_is_refused():
    with pytest.raises(ReferenceError, match="restores only a BF16 readout"):
        _scaled(_design(), 127, 0, result="f32")
