"""Independent type, state and arithmetic witnesses for the generated Atlas stages."""

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest

from tests.assertions import raises
from xdsl.context import Context
from xdsl.dialects.builtin import Builtin
from xdsl.parser import Parser
from xdsl.utils.exceptions import VerifyException

from merlin.contracts import load_design
from merlin.contracts.machine import generate_machine
from merlin.contracts.tile_runner import run
from merlin.contracts.virtual import virtual_files

SPEC = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"
RTL_CHAIN = SPEC.parents[3] / "tests/fixtures/atlas/mxu0-rtl-chain.json"


@pytest.fixture
def generated(tmp_path):
    root = tmp_path / "oot"
    generate_machine(load_design(SPEC), root)
    return root


def test_checked_stream(generated):
    spec = importlib.util.spec_from_file_location("machine", generated / "dialect/isa/machine.py")
    machine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(machine)
    ctx = Context()
    for dialect in (Builtin, machine.Machine):
        ctx.load_dialect(dialect)
    program = (generated / "tests/machine/stream.mlir").read_text()
    lines = program.splitlines()
    variants = [
        (program, True),
        ("\n".join(lines[:3] + ["}"]), False),  # redirect at end
        (program.replace("(%s1)", "(%s0)"), False),  # stale state
        (program.replace(lines[3], lines[2].replace("%s1 =", "%s2 =").replace("(%s0)", "(%s1)")), False),
    ]
    for source, legal in variants:
        module = Parser(ctx, source).parse_module()
        if legal:
            machine.verify_stream(module, machine.catalog)
        else:
            with pytest.raises(VerifyException):
                machine.verify_stream(module, machine.catalog)


def test_numeric_witnesses_and_typed_ssa(generated):
    from merlin.compiler.dialects.xdsl_context import make_context

    make_context()  # Merlin's frontend and the OOT must share the builtin FP8 type.
    path = generated / "tests/tile/mxu0_matmul.mlir"
    a, w = bytearray(1024), bytearray(1024)
    a[:3] = w[:3] = bytes([0x38, 0x18, 0x18])  # 1, 1/16, 1/16
    a[32 + 5], w[2 * 32 + 5] = 0xb8, 0x40  # asymmetric location, -1 * 2
    a[64], w[3 * 32] = 7, 0x38  # subnormal activation flushes
    actual = run(generated, path, "mxu0_matmul", bytes(a), bytes(w))
    expected = bytearray(2048)
    expected[0:2] = (0x3f80).to_bytes(2, "little")  # per-step ties-to-even
    expected[6:8] = (0x3f80).to_bytes(2, "little")
    expected[68:70] = (0xc000).to_bytes(2, "little")
    assert actual == expected
    a[15], w[15] = 0x78, 0x38  # 256 * 1 in exponent field 15
    expected[0:2] = (0x4380).to_bytes(2, "little")
    assert run(generated, path, "mxu0_matmul", bytes(a), bytes(w)) == expected
    a[15], w[15] = 0xfe, 0x7e  # -448 * 448
    expected[0:2] = (0xc844).to_bytes(2, "little")
    assert run(generated, path, "mxu0_matmul", bytes(a), bytes(w)) == expected
    for nan in (0x7f, 0xff):
        a[15] = nan
        with raises(ValueError, contains="NaN"):
            run(generated, path, "mxu0_matmul", bytes(a), bytes(w))
    source = path.read_text()
    for old, new in [("x32xf8", "x31xf8"), ("f8E4M3FN", "bf16"), ("32xbf16", "32xf32")]:
        path.write_text(source.replace(old, new))
        with pytest.raises(VerifyException):
            run(generated, path, "mxu0_matmul", bytes(a), bytes(w))


def test_virtual_derivation_requires_the_numeric_contract():
    design = deepcopy(load_design(SPEC))
    design.numerics["policy"]["reduction_cadence"] = "end"
    assert "tests/tile/mxu0_matmul.mlir" not in virtual_files(design)
    assert "tests/tile/mxu1_matmul.mlir" in virtual_files(design)
    design.numerics["reductions"]["anchored_dot"]["policy"]["accumulation"]["alignment"] = "rne"
    assert not virtual_files(design)


def test_narrow_operand_domain_keeps_its_limit(tmp_path):
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile
    from merlin.contracts.numerics.recipes import floating_recipe

    design = deepcopy(load_design(SPEC))
    mapping = "mxu0_matmul"
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = [1, 14]
    assert floating_recipe(design, mapping)["max_magnitude"] == 240
    generate_machine(design, tmp_path / "narrow")
    path = tmp_path / "narrow/tests/tile/mxu0_matmul.mlir"
    a, w = bytes([0x77]) + bytes(1023), bytes([0x38]) + bytes(1023)
    for evaluate in (lambda x: evaluate_virtual_tile(design, mapping, x, w),
                     lambda x: run(tmp_path / "narrow", path, mapping, x, w)):
        assert evaluate(a) == bytes.fromhex("7043") + bytes(2046)
        with raises(ValueError, contains="exponent 15"):
            evaluate(bytes([0x78]) + bytes(1023))


def test_mxu0_operands_in_exponent_field_15_match_the_stored_rtl_chain():
    """atlas-torchao's stored SystolicArrayTop run, extended to its K with the same contract."""
    import json

    from merlin.contracts.dialects.virtual import evaluate_virtual_tile, with_tile_reduction

    chain = json.loads(RTL_CHAIN.read_text())
    x, w, words = (bytes.fromhex(chain[key]) for key in ("activation", "weight", "result"))
    assert sum(code & 0x78 == 0x78 for code in x + w) == 477 and 0x7e in x
    design = deepcopy(load_design(SPEC))
    expanded, names = with_tile_reduction(design, ["mxu0_matmul"], chain["k"])
    assert evaluate_virtual_tile(expanded, names["mxu0_matmul"], x, w) == words
    changed = bytearray(x)
    changed[changed.index(0x7e)] = 0x7d
    assert evaluate_virtual_tile(expanded, names["mxu0_matmul"], bytes(changed), w) != words
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = [1, 14]
    expanded, names = with_tile_reduction(design, ["mxu0_matmul"], chain["k"])
    with raises(ValueError, contains="exponent 15"):
        evaluate_virtual_tile(expanded, names["mxu0_matmul"], x, w)
