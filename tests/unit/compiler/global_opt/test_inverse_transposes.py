import pytest
from xdsl.dialects import func, tensor
from xdsl.dialects.builtin import DenseArrayBase, StringAttr, TensorType, bf16, i64
from xdsl.dialects.linalg.ops import TransposeOp
from xdsl.dialects.test import TestOp as Unknown, TestWriteOp as Write

from merlin.compiler.global_opt.layout.propagation import cancel_inverse_transposes


def _copy(block, source, axes):
    ty = TensorType(bf16, [source.type.get_shape()[i] for i in axes])
    empty = tensor.EmptyOp([], ty)
    op = TransposeOp(source, empty.results[0], DenseArrayBase.from_list(i64, axes), ty)
    block.add_ops([empty, op])
    return op


def _group():
    ty = TensorType(bf16, [2, 2, 2])
    fn = func.FuncOp("group", ([ty, ty], [ty] * 4))
    block = fn.body.block
    x, y = block.args
    first = _copy(block, x, [1, 2, 0])
    a = _copy(block, first.results[0], [2, 0, 1])
    b = _copy(block, first.results[0], [2, 0, 1])
    block.add_op(func.ReturnOp(a.results[0], y, b.results[0], a.results[0]))
    fn.verify()
    return fn, first, a, b


def test_shared_inverses_preserve_every_return():
    fn, first, a, b = _group()
    block = fn.body.block
    x, y = block.args
    groups = cancel_inverse_transposes(fn, declared=lambda op: True, dense=lambda v: v is x)
    assert set(groups) == {first} and set(groups[first]) == {a, b}
    assert tuple(block.ops) == (block.last_op,)
    assert tuple(block.last_op.operands) == (x, y, x, x)


@pytest.mark.parametrize("change", ["unknown", "write", "late_write", "axes", "anchor", "reader", "strided", "stale"])
def test_refuse_entire_group(change):
    fn, first, a, b = _group()
    block = fn.body.block
    x, y = block.args
    if change in ("unknown", "write", "late_write"):
        effect = Unknown if change == "unknown" else Write
        block.insert_op_before(effect([x], [x.type]), block.last_op if change == "late_write" else b)
    if change == "axes":
        b.properties["permutation"] = DenseArrayBase.from_list(i64, [1, 2, 0])
    if change == "anchor":
        b.attributes["prov.int8_conversion"] = StringAttr("observed")
    if change == "reader":
        block.last_op.operands[1] = first.results[0]
    if change == "stale":
        first.operands[0] = y
    fn.verify()
    before = str(fn)
    assert not cancel_inverse_transposes(fn, declared=lambda op: True,
                                         dense=lambda v: change != "strided" and v is x)
    assert str(fn) == before
