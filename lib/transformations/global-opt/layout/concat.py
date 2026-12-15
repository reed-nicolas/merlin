"""Offer exact concat layouts without mutating the program used for replay."""

from dataclasses import dataclass

from xdsl.dialects import func, tensor
from xdsl.dialects.builtin import TensorType
from xdsl.dialects.linalg.ops import GenericOp, IndexOp, MatmulOp, ReduceOp, TransposeOp, YieldOp
from xdsl.traits import is_side_effect_free

from .propagation import ANCHOR, _fields, _permutation, _shape, pointwise_kind


@dataclass(frozen=True)
class ConcatLayout:
    sources: tuple[TransposeOp, ...]
    concat: tensor.ConcatOp
    restore: TransposeOp
    axis: int

    @property
    def inputs(self):
        return tuple(op.inputs[0] for op in self.sources)

    @property
    def members(self):
        copies = (*self.sources, self.restore)
        inits = tuple(op.outputs[0].owner for op in copies)
        return (*inits, *self.sources, self.concat, self.restore)


def _tensor_computation(op):
    if op.successors or not op.results:
        return False
    if type(op) in (GenericOp, ReduceOp, MatmulOp, TransposeOp):
        return (
            all(isinstance(v.type, TensorType) for v in (*op.operands, *op.results))
            and getattr(op, "library_call", None) is None
            and all(not inner.successors
                    and (type(inner) in (YieldOp, IndexOp) or is_side_effect_free(inner))
                    for region in op.regions for inner in region.walk())
        )
    return not op.regions and is_side_effect_free(op)


def _private_copy(op, block):
    if type(op) is not TransposeOp or op.parent is not block or pointwise_kind(op) != "transpose":
        return False
    source, init = op.operands
    return (
        ANCHOR not in op.attributes and op.results[0].has_one_use()
        and type(init.owner) is tensor.EmptyOp and init.owner.parent is block
        and init.has_one_use() and init.type == op.results[0].type
        and ANCHOR not in init.owner.attributes and pointwise_kind(init.owner) == "empty"
        and source.type.element_type == init.type.element_type
        and tuple(_shape(source)[i] for i in _permutation(op)) == _shape(init)
    )


def concat_layouts(block):
    """In a verified pure tensor block, commute matching copies through a private concat."""
    if type(block.last_op) is not func.ReturnOp or any(
        not _tensor_computation(op) for op in block.ops if op is not block.last_op
    ):
        return
    for concat in block.ops:
        if (type(concat) is not tensor.ConcatOp or len(concat.inputs) < 2
                or not _fields(concat, {"dim"}) or ANCHOR in concat.attributes
                or not concat.result.has_one_use()):
            continue
        restore = concat.result.get_user_of_unique_use()
        sources = tuple(value.owner for value in concat.inputs)
        if (not all(_private_copy(op, block) for op in (*sources, restore))
                or restore.inputs[0] is not concat.result):
            continue
        axes = _permutation(sources[0])
        dim = concat.dim.value.data
        if (not 0 <= dim < len(axes) or axes[dim] == dim
                or any(_permutation(op) != axes for op in sources[1:])
                or tuple(axes[i] for i in _permutation(restore)) != tuple(range(len(axes)))):
            continue
        yield ConcatLayout(sources, concat, restore, axes[dim])
