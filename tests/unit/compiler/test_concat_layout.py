"""An optional concat layout must preserve the source coordinates and private use chain."""

import pytest
from xdsl.dialects import func, tensor
from xdsl.dialects.builtin import DenseArrayBase, ModuleOp, TensorType, i32, i64
from xdsl.dialects.linalg.ops import TransposeOp

from merlin.compiler.global_opt.layout.concat import concat_layouts


def diamond(change=None):
    typ = TensorType(i32, (3, 3, 3))
    joined = TensorType(i32, (3, 6, 3))
    output = TensorType(i32, (3, 3, 6))
    results = [output]
    if change == "escape":
        results.append(typ)
    fn = func.FuncOp("join", ([typ, typ], results))
    block = fn.body.block

    def copy(value, axes, result=typ):
        init = tensor.EmptyOp([], result)
        op = TransposeOp(value, init.results[0], DenseArrayBase.from_list(i64, axes))
        block.add_ops([init, op])
        return op.results[0]

    a, b = block.args
    first = copy(a, [1, 2, 0])
    if change == "effect":
        block.add_op(func.CallOp("write", [a], [typ]))
    second = copy(b, [0, 2, 1] if change == "different" else [1, 2, 0])
    concat = tensor.ConcatOp([second, first], 1, joined)
    block.add_op(concat)
    value = copy(concat.result, [0, 2, 1] if change == "wrong_inverse" else [2, 0, 1], output)
    block.add_op(func.ReturnOp(value, first) if change == "escape" else func.ReturnOp(value))
    ModuleOp([func.FuncOp.external("write", [typ], [typ]), fn]).verify()
    return block


def test_concat_preserves_operand_order_and_maps_the_axis():
    block = diamond()
    layout, = concat_layouts(block)
    assert layout.inputs == tuple(reversed(block.args))
    assert layout.axis == 2
    assert set(layout.members) == set(block.ops) - {block.last_op}
    assert layout.restore.results[0] is block.last_op.operands[0]


@pytest.mark.parametrize("change", ["escape", "effect", "different", "wrong_inverse"])
def test_refuse_unsafe_concat(change):
    assert not list(concat_layouts(diamond(change)))
