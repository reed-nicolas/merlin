"""Exact row bodies survive automatic placement and verification."""

from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import arith, builtin, func

from merlin.compiler.frontend import FrontendProgram, ir
from merlin.compiler.interface.unary import emit
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import outlined
from merlin.contracts import load_design
from merlin.verification.reference import evaluate, storage_dtype


SPEC = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"


@pytest.mark.parametrize("name", ["row_max", "row_sum"])
def test_row_mapping(name):
    design = load_design(SPEC)
    mapping = design.software["elementwise_mappings"][name]
    assert mapping["result_shape"] == [32, 1]
    assert mapping["instruction"]["id"] == {"row_max": "VREDMAX_ROW_BF16", "row_sum": "VREDSUM_ROW_BF16"}[name]
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    result = builtin.TensorType(builtin.bf16, (32, 1))
    f = func.FuncOp("forward", ([tile], [result]))
    operation, = design.numerics["elementwise"][name]["operations"]
    empty, op = emit(f.args[0], operation)
    f.body.block.add_ops([empty, op, func.ReturnOp(*op.results)])
    source = FrontendProgram.from_prepared_ir(name, ir.print_generic(builtin.ModuleOp([f])))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
    dispatch, = outlined.dispatches(module)
    assert dispatch.elementwise().operation == operation
    assert dispatch.call.result_types == (result,)

    data = np.zeros((32, 32), dtype=storage_dtype("bf16"))
    # ((2^30 + 1) + (-2^30 + 1)) = 0. Left folding gives 1.
    data[0, :4] = [2**30, 1, -(2**30), 1]
    data[1, :4] = [2**30, -(2**30), 1, 1]
    data[2, :] = -0.
    data[3, 0] = -0.
    data[4, :3].view(np.uint16)[:] = [0xffc1, 0x7fc1, 0x7fc2]
    data[5, :3] = [1, 2**-8, 2**-8]
    data[6, 31] = -2
    with np.errstate(invalid="ignore"):
        actual, = evaluate(module, [data])
    expected = ([0, 0x4000, 0x8000, 0, 0x7fc0, 0x3f81, 0xc000] if name == "row_sum"
                else [0x4e80, 0x4e80, 0x8000, 0, 0x7fc2, 0x3f80, 0])
    np.testing.assert_array_equal(actual.view(np.uint16)[:, 0], expected + [0] * 25)

    if name == "row_sum":
        first, second, *_ = (op for op in dispatch.block.walk() if isinstance(op, arith.AddfOp))
        first.operands, second.operands = (first.lhs, second.lhs), (first.rhs, second.rhs)
        wrong, = evaluate(module, [data])
        assert wrong[0, 0] == 2
        with pytest.raises(ValueError):
            outlined.verify(module, [design])
    mapping["result_shape"] = [32, 32]
    with pytest.raises(ValueError, match="row reduction"):
        design.validate()


def test_residual_add_places_two_independent_tiles_on_the_truncating_adder():
    from examples.designs.atlas.spec.rows import evaluate as evaluate_row
    from merlin.compiler.interface.elementwise import emit_add

    design = load_design(SPEC)
    tile = builtin.TensorType(builtin.bf16, (32, 32))
    f = func.FuncOp("forward", ([tile, tile], [tile]))
    empty, add = emit_add(*f.args, rounding="truncate")
    f.body.block.add_ops([empty, add, func.ReturnOp(*add.results)])
    source = FrontendProgram.from_prepared_ir("residual_add", ir.print_generic(builtin.ModuleOp([f])))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    module = ir.parse(lower_prepared(source, [design], plan, outlined=True).text)
    dispatch, = outlined.dispatches(module)
    assert dispatch.call.operand_types == (tile, tile)
    assert dispatch.mapping == "bias" and dispatch.elementwise().rounding == "truncate"
    assert design.software["elementwise_mappings"][dispatch.mapping]["instruction"]["id"] == "VADD_BF16"

    # Penguin 6184baa. The first sum would be 0x3f81 with nearest-even rounding.
    x = np.full((32, 32), 0x3f80, np.uint16)
    y = np.zeros_like(x)
    y[:4, 0] = [0x3bc0, 0x3f80, 0xffc1, 0xbf80]
    expected = x.copy()
    expected[:4, 0] = [0x3f80, 0x4000, 0x7fc0, 0]
    actual, = evaluate(module, [a.view(storage_dtype("bf16")) for a in (x, y)])
    np.testing.assert_array_equal(actual.view(np.uint16), expected)
    np.testing.assert_array_equal(evaluate_row("residual_add", x, residual=y), expected)
    with pytest.raises(ValueError, match="expects inputs"):
        evaluate_row("residual_add", x, other=y)
