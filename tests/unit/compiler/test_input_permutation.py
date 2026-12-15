from types import SimpleNamespace

import pytest
from xdsl.dialects.builtin import DenseArrayBase, TensorType, i8, i64
from xdsl.dialects.func import FuncOp, ReturnOp
from xdsl.dialects.linalg.ops import TransposeOp
from xdsl.dialects.tensor import EmptyOp

from merlin.compiler.placement.automatic import apply_patterns, input_permutations


def test_private_permutation():
    a, b = TensorType(i8, (2, 3)), TensorType(i8, (3, 2))
    block = FuncOp("f", ([a], [a])).body.block
    first, second = EmptyOp([], b), EmptyOp([], a)
    x = TransposeOp(block.args[0], first.results[0], DenseArrayBase.from_list(i64, [1, 0]))
    y = TransposeOp(x.results[0], second.results[0], DenseArrayBase.from_list(i64, [1, 0]))
    block.add_ops([first, x, second, y, ReturnOp(y)])
    block.parent_op().verify()
    ops = list(block.ops)
    declaration = {y.name: (0, (1, 0))}
    regions = list(input_permutations(ops, declaration))
    assert [r["ops"] for r in regions] == [[0, 1, 3]]
    assert not list(input_permutations(ops, {y.name: (0, (0, 1))}))
    design = SimpleNamespace(name="test", sha256="a" * 64)
    assert apply_patterns(block, design, regions, {})[0] == list(enumerate(ops))
    selected, _ = apply_patterns(block, design, regions, {"prefer": ["input_permutation"]})
    assert selected == list(enumerate(ops))[2:]


@pytest.mark.parametrize("shared", ["result", "destination"])
def test_shared_permutation(shared):
    a, b = TensorType(i8, (2, 3)), TensorType(i8, (3, 2))
    func = FuncOp("f", ([a], [a, a if shared == "result" else b]))
    block = func.body.block
    axes = DenseArrayBase.from_list(i64, [1, 0])
    dest, out = EmptyOp([], b), EmptyOp([], a)
    x = TransposeOp(block.args[0], dest.results[0], axes)
    y = TransposeOp(x.results[0], out.results[0], axes)
    block.add_ops([dest, x, out, y])
    if shared == "result":
        other = EmptyOp([], a)
        block.add_op(other)
        reader = TransposeOp(x.results[0], other.results[0], axes)
    else:
        reader = TransposeOp(block.args[0], dest.results[0], axes)
    block.add_ops([reader, ReturnOp(y, reader)])
    func.verify()
    assert not list(input_permutations(list(block.ops), {y.name: (0, (1, 0))}))
