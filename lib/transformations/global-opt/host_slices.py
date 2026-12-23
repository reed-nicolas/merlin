"""Rewrite the joins and slices of a host phase, so that it writes no tensor of which it reads or returns parts."""

from collections.abc import Iterable
from functools import reduce
from itertools import chain
from math import prod

from xdsl.dialects.bufferization import MaterializeInDestinationOp
from xdsl.dialects.builtin import AffineMapAttr, ArrayAttr, TensorType
from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr
from xdsl.dialects.tensor import CollapseShapeOp, ConcatOp, EmptyOp, ExpandShapeOp, ExtractSliceOp, InsertSliceOp
from xdsl.ir import Block, Operation, SSAValue
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr, AffineExpr, AffineMap
from xdsl.rewriter import InsertPoint, Rewriter


def _split_join(join: ConcatOp) -> None:
    """Insert each part of a static join into one empty tensor, as upstream's decompose_concat pattern does.

    That pattern drops the attributes of the join, and they name the captured operation that the phase computes.
    """
    if any(size < 0 for value in (*join.operands, join.result) for size in value.type.get_shape()):
        return
    empty = EmptyOp((), join.result.type)
    steps, axis, offset = [empty], join.dim.value.data, 0
    for part in join.inputs:
        shape = part.type.get_shape()
        offsets = [0] * len(shape)
        offsets[axis] = offset
        steps.append(InsertSliceOp.from_static_parameters(part, steps[-1].results[0], offsets, shape))
        steps[-1].attributes.update(join.attributes)
        offset += shape[axis]
    Rewriter.replace_op(join, steps)


def _place(op: ExtractSliceOp | InsertSliceOp, part: SSAValue) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """The offsets and sizes of a static slice or insert of PART, or None if it has strides or drops dimensions."""
    offsets, sizes, strides = (values.get_values() for values in (op.static_offsets, op.static_sizes, op.static_strides))
    if op.offsets or op.sizes or op.strides or set(strides) != {1} or part.type != TensorType(part.type.element_type, sizes):
        return None
    return offsets, sizes


def _replace_slices(same: list[ExtractSliceOp], steps: list[Operation], named: Iterable[Operation]) -> None:
    """Replace some equal slices by STEPS at the first of them. The steps carry the source sites of all NAMED operations."""
    cut = reduce(lambda a, b: a if a.is_before_in_block(b) else b, same)
    sites = dict.fromkeys(site for op in named for site in op.attributes.get("prov.original_sites", ()))
    for op in steps:
        op.attributes.update({**cut.attributes, **({"prov.original_sites": ArrayAttr(sites)} if sites else {})})
    for other in same:
        if other is not cut:
            Rewriter.replace_op(other, [], [cut.result])
    Rewriter.replace_op(cut, steps)


def _slice_insert(insert: InsertSliceOp) -> list[InsertSliceOp]:
    """Read the slices of an insert from the two tensors that their elements come from, so no phase writes the whole result.

    Upstream's ExtractSliceOfPadTensorSwapPattern does this for a tensor.pad. It has no pass, and a pad arrives here as an
    insert into a splat. An insert with another reader stays, since its whole result is written anyway. Equal slices become
    one, or a tensor that is inserted twice would double them. The return value lists the inserts for slices that take
    elements from both tensors, since a slice can be sliced again.
    """
    cuts, equal, inserts = [use.operation for use in insert.result.uses], {}, []
    if not cuts or not all(isinstance(cut, ExtractSliceOp) for cut in cuts):
        return []
    places = [_place(insert, insert.source), *(_place(cut, cut.result) for cut in cuts)]
    if None in places:
        return []
    (first, extent), *places = places
    for cut, place in zip(cuts, places, strict=True):
        equal.setdefault(place, []).append(cut)
    for (start, size), same in equal.items():
        steps = []
        low = [max(pair) for pair in zip(start, first, strict=True)]
        shared = [min(a + n, b + m) - at for a, n, b, m, at in zip(start, size, first, extent, low, strict=True)]
        if min(shared) > 0:
            offsets = [at - b for at, b in zip(low, first, strict=True)]
            steps.append(ExtractSliceOp.from_static_parameters(insert.source, offsets, shared))
        if not steps or shared != list(size):
            # A slice of an empty tensor is a smaller one. The regular pipeline lacks upstream's fold, fold_tensor_empty.
            steps.append(EmptyOp((), same[0].result.type) if isinstance(insert.dest.owner, EmptyOp)
                         else ExtractSliceOp.from_static_parameters(insert.dest, start, size))
        if len(steps) == 2:
            offsets = [at - a for at, a in zip(low, start, strict=True)]
            inserts.append(InsertSliceOp.from_static_parameters(*(op.results[0] for op in steps), offsets, shared))
            steps.append(inserts[-1])
        _replace_slices(same, steps, (*same, insert))
    Rewriter.erase_op(insert)
    return inserts


def _place_reshaped(result: SSAValue) -> SSAValue:
    """Join the parts of a reshaped result in the memory of that result.

    The pass eliminate-empty-tensors writes a part straight into the join that takes it, but it does not follow a
    reshape. So a join that is returned under another shape would be written once by itself and once as the result.
    The region returns the memory itself, and the copy of the reshaped join onto it folds after bufferization. A longer
    chain than a collapse and an expand can keep that copy, so it is left alone. A join with another reader keeps its
    own memory.
    """
    views, value, insert = [], result, None
    while len(views) < 2 and isinstance(value.owner, CollapseShapeOp | ExpandShapeOp):
        views.append(value.owner)
        value = value.owner.src
    while value.has_one_use() and isinstance(value.owner, InsertSliceOp):
        insert, value = value.owner, value.owner.dest
    shapes = [size for view in views for end in (view.src, view.result) for size in end.type.get_shape()]
    if not views or insert is None or not isinstance(value.owner, EmptyOp) or min(shapes) < 0:
        return result
    memory = EmptyOp((), result.type)
    steps = [memory]
    for view in views:
        place, shape = steps[-1].results[0], view.src.type
        if isinstance(view, CollapseShapeOp):
            steps.append(ExpandShapeOp(place, [], view.reassociation, shape.get_shape(), shape))
        else:
            steps.append(CollapseShapeOp.build(operands=[place], result_types=[shape],
                                               properties={"reassociation": view.reassociation}))
    Rewriter.insert_op(steps, InsertPoint.before(insert))
    insert.operands[1] = steps[-1].results[0]
    place = MaterializeInDestinationOp.build(operands=[result, memory.results[0]], result_types=[[result.type]])
    Rewriter.insert_op(place, InsertPoint.after(views[0]))
    return place.results[0]


def _steps(shape: tuple[int, ...]) -> list[int]:
    return [prod(shape[axis + 1:]) for axis in range(len(shape))]


def _slice_broadcast(broadcast: GenericOp) -> list[GenericOp]:
    """Broadcast each slice of a broadcast from the source, so no phase writes the whole result to read parts of it.

    Upstream's pattern for this, linalg::populateBubbleUpExtractSliceOpPatterns, has no pass, and a reshape that merges
    the broadcast dimension with another one stays between the two operations.

    A reshape keeps the flat position of each element, so a slice lines up with the broadcast if each of its axes runs
    along one loop. If a slice does not, or if anything else reads the broadcast, its whole result is written. So is that
    of a permute, since each slice would load the lines of the source again. Equal slices become one. The return value
    lists the new broadcasts, since a slice can be sliced again.
    """
    if len(broadcast.inputs) != 1 or len(broadcast.outputs) != 1 or not isinstance(broadcast.inputs[0].type, TensorType):
        return []
    source, target = (attribute.data for attribute in broadcast.indexing_maps)
    loops = broadcast.results[0].type.get_shape()
    order = [axis.position for axis in source.results if isinstance(axis, AffineDimExpr)]
    if (min(loops, default=0) < 1 or broadcast.body.block.last_op.operands[0] is not broadcast.body.block.args[0]
            or any(kind.data is not IteratorType.PARALLEL for kind in broadcast.iterator_types)
            or target != AffineMap.identity(len(loops)) or order != sorted(set(order))
            or not all(isinstance(axis, AffineDimExpr | AffineConstantExpr) for axis in source.results)):
        return []
    steps = {step: loop for loop, (step, size) in enumerate(zip(_steps(loops), loops, strict=True)) if size > 1}
    equal, reshapes, values = {}, [], [(broadcast.results[0], (broadcast,))]
    while values:
        value, path = values.pop()
        shape = value.type.get_shape()
        for op in [use.operation for use in value.uses]:
            if isinstance(op, CollapseShapeOp | ExpandShapeOp):
                reshapes.append(op)
                values.append((op.result, (*path, op)))
                continue
            if not isinstance(op, ExtractSliceOp) or min(shape, default=0) < 0 or not (place := _place(op, op.result)):
                return []
            first = sum(offset * step for offset, step in zip(place[0], _steps(shape), strict=True))
            start = [first // step % size for step, size in zip(_steps(loops), loops, strict=True)]
            along = {steps.get(step): (AffineExpr.dimension(axis), size)
                     for axis, (step, size) in enumerate(zip(_steps(shape), place[1], strict=True)) if size > 1}
            if any(loop is None or start[loop] + size > loops[loop] for loop, (_, size) in along.items()):
                return []
            equal.setdefault((tuple(start), tuple(along.items()), op.result.type), []).append((*path, op))
    parts = []
    for (start, along, result), paths in equal.items():
        along = dict(along)
        read = [(start[axis.position], *along.get(axis.position, (AffineExpr.constant(0), 1)))
                if isinstance(axis, AffineDimExpr) else (axis.value, AffineExpr.constant(0), 1) for axis in source.results]
        offsets, axes, sizes = zip(*read, strict=True) if read else ((), (), ())
        box, empty = ExtractSliceOp.from_static_parameters(broadcast.inputs[0], offsets, sizes), EmptyOp((), result)
        rank = len(result.get_shape())
        parts.append(GenericOp(box.results, empty.results, broadcast.body.clone(),
                               [AffineMapAttr(AffineMap(rank, 0, axes)), AffineMapAttr(AffineMap.identity(rank))],
                               [IteratorTypeAttr(IteratorType.PARALLEL)] * rank, [result]))
        _replace_slices([path[-1] for path in paths], [box, empty, parts[-1]], chain.from_iterable(paths))
    if parts:
        for op in (*reversed(reshapes), broadcast):
            Rewriter.erase_op(op)
    return parts


def simplify_host_slices(block: Block) -> None:
    """Split the static joins of a phase, read slices of inserts and broadcasts from their sources, and place reshaped
    results.
    """
    for op in list(block.ops):
        if isinstance(op, ConcatOp):
            _split_join(op)
    inserts = [op for op in block.ops if isinstance(op, InsertSliceOp)]
    while inserts:
        inserts += _slice_insert(inserts.pop())
    broadcasts = [op for op in block.ops if isinstance(op, GenericOp)]
    while broadcasts:
        broadcasts += _slice_broadcast(broadcasts.pop())
    block.last_op.operands = [_place_reshaped(result) for result in block.last_op.operands]
