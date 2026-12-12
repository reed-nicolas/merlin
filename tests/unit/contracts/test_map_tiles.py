"""Standalone map tiles: N input tiles, M results, and an independent reference engine each."""

import copy
import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.tiles import SOURCE, TILE, contract_digest, materialize_tiles, tile_program
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.model import Design
from merlin.verification.reference import ReferenceError
from merlin.verification.tile import evaluator

ROOT = Path(__file__).resolve().parents[3]
WORDS = np.arange(1 << 16, dtype="<u2")
RELU = np.where(((WORDS >> 15) == 1) & ((WORDS & 0x7FFF) <= 0x7F80), 0, WORDS).astype("<u2").tobytes()
SCALE = {"codec": "E8M0", "elements": "group", "bias": 127, "minimum_absmax": 2.0 ** -126, "nonfinite_code": 255,
         "exponent_shift": 8,
         "encode": "floor(log2(max(minimum_absmax, max(abs(values))))) - exponent_shift + bias, clamped to [0,254]",
         "decode": "2**(code - bias), for codes 0 through 254"}
CODES = {"format": "fp8.e4m3.raw", "rounding": "rne", "finite_max": 448,
         "subnormal": "flush_to_positive_zero", "nan": "positive_zero", "infinity": "saturate"}


def _toy(*, maps=None, mappings=None, base="gemmini"):
    """A neutral design: the matrix example plus one table-defined map and one grouped quantizer."""
    design = load_design(ROOT / "examples/designs" / base / "spec")
    software, numerics = copy.deepcopy(design.software), copy.deepcopy(design.numerics)
    numerics["formats"].update({
        "wide": {"kind": "floating", "bits": 16, "name": "bf16.raw"},
        "code": {"kind": "floating", "bits": 8, "name": "fp8.e4m3.raw"},
        "exponent": {"kind": "unsigned_integer", "bits": 8},
    })
    numerics["maps"] = maps if maps is not None else {
        "rectify": {"inputs": ["wide"], "results": ["wide"], "policy": {
            "model": {"engine": "bf16_unary_table", "version": 1},
            "table_sha256": hashlib.sha256(RELU).hexdigest()}},
        "quantize": {"inputs": ["wide"], "results": ["code", "exponent"], "policy": {
            "model": {"engine": "scaled_fp8_quantize", "version": 1},
            "operand_scale": SCALE, "input_scale_direction": "divide", "codes": CODES}},
    }
    from merlin.contracts.isa.policy import forbidden

    memory = next(iter(software["memories"]))
    load, store = [i["id"] for i in design.isa["instructions"] if i["id"] not in forbidden(design)][:2]
    stages = [{"role": "load", "instruction": load, "controls": []},
              {"role": "store", "instruction": store, "controls": []}]
    row = {"operation": "map", "tile": [4, 8], "operand_storage": memory, "result_storage": memory, "stages": stages}
    software["mappings"].update(mappings if mappings is not None else {
        "rectify_tile": {**row, "arithmetic": "rectify"},
        "quantize_tile": {**row, "arithmetic": "quantize", "group": {"axes": "trailing", "rank": 2}},
        "quantize_rows": {**row, "arithmetic": "quantize", "group": {"axes": "trailing", "rank": 1}},
    })
    return design, Design(**{**{f.name: getattr(design, f.name) for f in dataclasses.fields(design)},
                             "software": software, "numerics": numerics})


def _run(design, mapping, *arrays, tables=None):
    module = ir.parse(tile_program(design, mapping))
    op = next(op for op in module.walk() if ir.op_name(op) == TILE)
    env = {id(value): array for value, array in zip(op.operands, arrays, strict=True)}
    return evaluator([design], tables)(op, env)


def _bf16(words):
    import ml_dtypes
    return np.asarray(words, dtype="<u2").view(ml_dtypes.bfloat16)


def test_map_tiles_declare_n_inputs_and_m_results():
    _, design = _toy()
    text = tile_program(design, "quantize_tile")
    assert "tensor<4x8xbf16>" in text and "tensor<4x8xf8E4M3FN>" in text and "tensor<1x1xui8>" in text
    assert "tensor<4x1xui8>" in tile_program(design, "quantize_rows")
    module = ir.parse(tile_program(design, "rectify_tile").replace(TILE, SOURCE))
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    assert materialize_tiles(module, [design], recipe)[0]["mapping"] == "rectify_tile"
    assert verify(module, [design]) == {"dispatches": {design.name: 1}, "contractions": {design.name: 0}, "host_ops": 0}
    with pytest.raises(InterfaceError, match="invalid typed tile"):
        verify(module, None)  # without the design, a map tile's arity cannot be checked
    module = ir.parse(tile_program(design, "quantize_tile"))
    assert verify(module, [design])["dispatches"] == {design.name: 1}
    with pytest.raises(InterfaceError, match="takes no seed"):
        tile_program(design, "rectify_tile", seeded=True)
    digests = {contract_digest(design, m) for m in ("rectify_tile", "quantize_tile", "quantize_rows")}
    assert len(digests) == 3


def test_matrix_tiles_are_unchanged_by_declared_maps():
    for base in ("gemmini", "atlas", "mx_gemmini"):
        plain, design = _toy(base=base)
        assert set(virtual_tile_signatures(design)) == set(virtual_tile_signatures(plain))
        for mapping, row in plain.software["mappings"].items():
            assert contract_digest(design, mapping) == contract_digest(plain, mapping)
    plain, design = _toy(base="atlas")
    assert (tile_program(design, "mxu1_matmul", seeded=True).replace(design.sha256, plain.sha256)
            == tile_program(plain, "mxu1_matmul", seeded=True))


def test_unary_table_engine_needs_its_declared_table():
    _, design = _toy()
    x = _bf16([[0x3F80, 0xBF80, 0x8000, 0x0000, 0x7F80, 0xFF80, 0x7FC0, 0x0001]] * 4)
    y, = _run(design, "rectify_tile", x, tables={(design.name, "rectify_tile"): RELU})
    assert y.view("<u2")[0].tolist() == [0x3F80, 0, 0, 0, 0x7F80, 0, 0x7FC0, 0x0001]
    wrong = bytearray(RELU)
    wrong[0] ^= 1
    with pytest.raises(ReferenceError, match="table_sha256"):
        evaluator([design], {(design.name, "rectify_tile"): bytes(wrong)})
    with pytest.raises(ReferenceError, match="not defined by a table"):
        evaluator([design], {(design.name, "quantize_tile"): RELU})
    with pytest.raises(ReferenceError, match="not a selected map"):
        evaluator([design], {("other", "rectify_tile"): RELU})
    with pytest.raises(ReferenceError, match="bound table words"):
        _run(design, "rectify_tile", x)


def _device_pack(words, exponent):
    """A bit-level divide pack, written independently of the engine: RNE to 3 fraction bits."""
    raw = words.astype(np.int32)
    sign, field, mant = raw >> 15, (raw >> 7) & 255, raw & 127
    adjusted = field - 127 - exponent
    sig = 128 | mant
    rounded = (sig >> 4) + (((sig & 8) != 0) & (((sig & 7) != 0) | (((sig >> 4) & 1) != 0)))
    adjusted = adjusted + (rounded == 16)
    frac = (np.where(rounded == 16, 8, rounded) - 8) & 7
    saturated = (adjusted > 8) | ((adjusted == 8) & (frac == 7))
    out = (sign << 7) | ((adjusted + 7) << 3) | frac
    out = np.where(saturated, (sign << 7) | 126, out)
    out = np.where(adjusted < -6, 0, out)
    out = np.where(field == 255, np.where(mant != 0, 0, (sign << 7) | 126), out)
    return np.where(field == 0, 0, out).astype(np.uint8)


def test_scaled_quantize_engine_returns_codes_and_one_e8m0_code_per_group():
    _, design = _toy()
    x = _bf16([[0x4040, 0xBF80, 0x0000, 0x8000, 0x4380, 0x3580, 0x0001, 0x43E8]] + [[0] * 8] * 3)
    codes, scale = _run(design, "quantize_tile", x)
    assert scale.tolist() == [[127 + 8 - 8]]  # max |x| is 464 = 2**8 * 1.8125
    # 3 -> 3, -1 -> -1, +-0 -> +0, 256 -> 256, below 2**-6 -> +0, 464 saturates to 448
    assert codes.view(np.uint8)[0].tolist() == [0x44, 0xB8, 0, 0, 0x78, 0, 0, 0x7E]
    rows = _bf16(np.zeros((4, 8), dtype="<u2"))
    codes, scale = _run(design, "quantize_rows", rows)
    assert scale.tolist() == [[0]] * 4 and not codes.view(np.uint8).any()  # minimum_absmax clamps to 0

    rng = np.random.default_rng(7)
    for _ in range(64):
        words = rng.integers(0, 1 << 16, size=(4, 8), dtype=np.uint16)
        words[rng.random((4, 8)) < 0.5] &= 0xC7FF  # keep many groups in the exponent range
        values = (words.astype(np.uint32) << 16).view(np.float32)
        if not np.all(np.isfinite(values)):
            continue
        maximum = np.maximum(np.max(np.abs(values), axis=1, keepdims=True), 2.0 ** -126)
        expected = np.clip(np.frexp(maximum.astype(np.float64))[1] - 9 + 127, 0, 254)
        codes, scale = _run(design, "quantize_rows", _bf16(words))
        assert scale.tolist() == expected.tolist()
        assert codes.view(np.uint8).tolist() == _device_pack(words, expected - 127).tolist()


def test_quantize_clamps_scale_codes_and_refuses_nonfinite_groups():
    _, design = _toy()
    codes, scale = _run(design, "quantize_tile", _bf16(np.full((4, 8), 0x0001, dtype="<u2")))
    assert scale.tolist() == [[0]] and not codes.view(np.uint8).any()
    codes, scale = _run(design, "quantize_tile", _bf16(np.full((4, 8), 0x7F7F, dtype="<u2")))
    assert scale.tolist() == [[127 + 127 - 8]] and set(codes.view(np.uint8).ravel().tolist()) == {0x7E}
    with pytest.raises(ReferenceError, match="nonfinite input"):
        _run(design, "quantize_tile", _bf16(np.full((4, 8), 0x7F80, dtype="<u2")))


@pytest.mark.parametrize("change, message", [
    (lambda m, r: r["rectify_tile"].update(arithmetic="missing"), "unknown map arithmetic"),
    (lambda m, r: r["rectify_tile"].update(tile=[4, 8, 2]), "rank 2"),
    (lambda m, r: r["rectify_tile"].update(reduction="x"), "invalid map mapping fields"),
    (lambda m, r: r["quantize_tile"].update(group={"axes": "leading", "rank": 1}), "trailing rank"),
    (lambda m, r: m["rectify"].update(inputs=["unknown"]), "known numerical formats"),
    (lambda m, r: m["rectify"]["policy"].pop("model"), "arithmetic model"),
    (lambda m, r: r["rectify_tile"]["stages"].append({"role": "x", "instruction": "NOPE", "controls": []}),
     "unknown instruction"),
])
def test_design_refuses_malformed_maps(change, message):
    _, design = _toy()
    maps = copy.deepcopy(design.numerics["maps"])
    rows = {k: copy.deepcopy(v) for k, v in design.software["mappings"].items() if v["operation"] == "map"}
    change(maps, rows)
    with pytest.raises(ValueError, match=message):
        _toy(maps=maps, mappings=rows)


def test_engines_refuse_unsupported_records():
    _, design = _toy()
    maps = copy.deepcopy(design.numerics["maps"])
    maps["rectify"]["policy"]["model"]["version"] = 2
    maps["quantize"]["policy"]["codes"] = {**CODES, "rounding": "toward_zero"}
    _, changed = _toy(maps=maps)
    with pytest.raises(InterfaceError, match="no reference engine"):
        tile_program(changed, "rectify_tile")
    with pytest.raises(InterfaceError, match="codes record"):
        tile_program(changed, "quantize_tile")


def test_matrix_only_consumers_skip_map_rows():
    from merlin.contracts.hardware.facts import derive
    from merlin.contracts.numerics.formats import quant_formats
    from merlin.oot.repository.scheme_contracts import design_schemes

    for base in ("gemmini", "atlas"):
        plain, design = _toy(base=base)
        assert set(quant_formats(design)["mappings"]) == set(plain.software["mappings"])
        assert len(design_schemes(design)) == len(design_schemes(plain))
        derive(design)
