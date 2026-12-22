"""Named instructions are bound to every input encoding in the selected reference."""

from base64 import b64encode
import lzma
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, builtin

from merlin.compiler.frontend import ir
from merlin.compiler.interface.elementwise import witness
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.contracts.numerics.elementwise import reference_table
from merlin.verification.reference import evaluate, storage_dtype


SPEC = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"


@pytest.mark.parametrize("name,instruction", [
    ("tanh", "VTANH"), ("sin", "VSIN"), ("cos", "VCOS"),
    ("exp", "VEXP"), ("reciprocal", "VRECIP_BF16"), ("square", "VSQUARE_BF16"), ("sqrt", "VSQRT"),
])
def test_named_unary(name, instruction):
    design = load_design(SPEC)
    assert design.software["elementwise_mappings"][name]["instruction"] == {"id": instruction}
    row = design.numerics["elementwise"][name]
    words = reference_table(row)
    module = ir.parse(witness(design, name, name, 32))
    outlined.verify(module, [design])
    dispatch, = outlined.dispatches(module)
    assert dispatch.elementwise().sha256 == row["sha256"]
    inputs = np.arange(65536, dtype=np.uint16).view(storage_dtype("bf16")).reshape(-1, 32, 32)
    actual = np.stack([evaluate(module, [x])[0] for x in inputs])
    np.testing.assert_array_equal(actual.view(np.uint16).ravel(), np.frombuffer(words, dtype="<u2"))

    # The source body and the design are independently checked.
    corrupt = words[:-1] + bytes([words[-1] ^ 1])
    constant = next(op for op in dispatch.block.walk() if isinstance(op, arith.ConstantOp))
    constant.properties["value"] = builtin.DenseIntOrFPElementsAttr(constant.value.type, builtin.BytesAttr(corrupt))
    with pytest.raises(ValueError, match="numerical limits"):
        outlined.verify(module, [design])
    row["words_xz"] = b64encode(lzma.compress(corrupt)).decode("ascii")
    with pytest.raises(ValueError, match="digest mismatch"):
        design.validate()


def test_design_names_its_unary_table():
    design = load_design(SPEC)
    row = design.numerics["elementwise"]["exp"]
    row["operations"] = ["exponential"]
    design.validate()
    module = ir.parse(witness(design, "exp", "exponential", 32))
    dispatch, = outlined.dispatches(module)
    assert dispatch.elementwise().operation == "exponential"
    for invalid in ("add", "maximum", "bad name"):
        row["operations"] = [invalid]
        with pytest.raises(ValueError, match="unary table operation"):
            design.validate()
