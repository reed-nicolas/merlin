"""Rewrite the static joins and slices of a host phase.

It then need not write a whole tensor to read or return parts of it.
"""

from functools import reduce
from math import prod
from pathlib import Path

from xdsl.dialects.bufferization import MaterializeInDestinationOp
from xdsl.dialects.builtin import ArrayAttr, TensorType, UnitAttr
from xdsl.dialects.func import FuncOp
from xdsl.dialects.linalg.ops import GenericOp
from xdsl.dialects.tensor import CollapseShapeOp, ConcatOp, EmptyOp, ExpandShapeOp, ExtractSliceOp, InsertSliceOp
from xdsl.ir import Block, SSAValue
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.traits import is_side_effect_free

from merlin.compiler.frontend import ir
from merlin.compiler.ir.certificates import ir_text
from merlin.compiler.schedule.transform import apply_sequence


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


def _slice_insert(insert: InsertSliceOp) -> list[InsertSliceOp]:
    """Read the slices of an insert from the two tensors that their elements come from, so no phase writes the whole result.

    Upstream's ExtractSliceOfPadTensorSwapPattern does this for a tensor.pad. It has no pass, and a pad arrives here as an
    insert into a splat. An insert with another reader stays, since its whole result is written anyway, and so does one with a
    slice in another block. Equal slices become one, or a tensor that is inserted twice would double them. The return value lists the inserts for slices that take
    elements from both tensors, since a slice can be sliced again.
    """
    cuts, places, equal, inserts = [use.operation for use in insert.result.uses], [], {}, []
    if not cuts or not all(isinstance(cut, ExtractSliceOp) and cut.parent is insert.parent for cut in cuts):
        return []
    for op, part in (insert, insert.source), *((cut, cut.result) for cut in cuts):
        offsets, sizes, strides = (values.get_values() for values in (op.static_offsets, op.static_sizes, op.static_strides))
        if op.offsets or op.sizes or op.strides or set(strides) != {1} or part.type != TensorType(part.type.element_type, sizes):
            return []
        places.append((offsets, sizes))
    (first, extent), *places = places
    for cut, place in zip(cuts, places, strict=True):
        equal.setdefault(place, []).append(cut)
    for (start, size), same in equal.items():
        cut, steps = reduce(lambda a, b: a if a.is_before_in_block(b) else b, same), []
        low = [max(pair) for pair in zip(start, first, strict=True)]
        shared = [min(a + n, b + m) - at for a, n, b, m, at in zip(start, size, first, extent, low, strict=True)]
        if min(shared) > 0:
            offsets = [at - b for at, b in zip(low, first, strict=True)]
            steps.append(ExtractSliceOp.from_static_parameters(insert.source, offsets, shared))
        if not steps or shared != list(size):
            # A slice of an empty tensor is a smaller one. The regular pipeline lacks upstream's fold, fold_tensor_empty.
            steps.append(EmptyOp((), cut.result.type) if isinstance(insert.dest.owner, EmptyOp)
                         else ExtractSliceOp.from_static_parameters(insert.dest, start, size))
        if len(steps) == 2:
            offsets = [at - a for at, a in zip(low, start, strict=True)]
            inserts.append(InsertSliceOp.from_static_parameters(*(op.results[0] for op in steps), offsets, shared))
            steps.append(inserts[-1])
        sites = dict.fromkeys(site for op in (*same, insert) for site in op.attributes.get("prov.original_sites", ()))
        for op in steps:
            op.attributes.update({**cut.attributes, **({"prov.original_sites": ArrayAttr(sites)} if sites else {})})
        for other in same:
            if other is not cut:
                Rewriter.replace_op(other, [], [cut.result])
        Rewriter.replace_op(cut, steps)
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


def simplify_host_slices(block: Block) -> None:
    """Split the static joins of a phase, read slices of an insert from its two tensors, and place reshaped results."""
    for op in list(block.ops):
        if isinstance(op, ConcatOp):
            _split_join(op)
    inserts = [op for op in block.ops if isinstance(op, InsertSliceOp)]
    while inserts:
        inserts += _slice_insert(inserts.pop())
    block.last_op.operands = [_place_reshaped(result) for result in block.last_op.operands]


def _split_slice(cut: ExtractSliceOp) -> None:
    """Split a slice of a collapsed tensor where it crosses from one index of an outer dimension into the next.

    Upstream's bubble_up_extract_slice moves a slice in front of the reshape only if one box of the source holds it.
    """
    view, start, sizes = cut.source.owner, cut.static_offsets.get_values(), cut.static_sizes.get_values()
    if cut.result.type.get_shape() != sizes:
        return
    shape = view.src.type.get_shape()
    for axis, group in enumerate(view.reassociation):
        first, end, extents = start[axis], start[axis] + sizes[axis], [shape[index.value.data] for index in group]
        for block in (prod(extents[i:]) for i in range(1, len(extents))):
            if first // block == (end - 1) // block or not (first % block or end % block):
                continue
            at = (first // block + 1) * block if first % block else end // block * block
            steps = [EmptyOp((), cut.result.type)]
            for low, high in (first, at), (at, end):
                offsets, extent, place = list(start), list(sizes), [0] * len(start)
                offsets[axis], extent[axis], place[axis] = low, high - low, low - first
                part = ExtractSliceOp.from_static_parameters(cut.source, offsets, extent)
                steps += [part, InsertSliceOp.from_static_parameters(part, steps[-1].results[0], place, extent)]
            for op in steps:
                op.attributes.update(cut.attributes)
            Rewriter.replace_op(cut, steps)
            _split_slice(steps[1])
            _split_slice(steps[3])
            return


def _slices(value: SSAValue) -> list[ExtractSliceOp] | None:
    """Return the static slices with stride 1 that read VALUE or a collapse of it, or None if anything else does."""
    found = []
    for use in value.uses:
        op = use.operation
        if isinstance(op, CollapseShapeOp):
            if (more := _slices(op.result)) is None:
                return None
            found += more
        elif (isinstance(op, ExtractSliceOp) and op.parent is value.owner.parent and not (op.offsets or op.sizes or op.strides)
              and set(op.static_strides.get_values()) == {1}):
            found.append(op)
        else:
            return None
    return found


def _elements(op: GenericOp) -> int:
    """Return how many elements OP computes, or 0 if it may not be computed in parts or more than once."""
    kinds = [value.type for value in op.results]
    pure = all(is_side_effect_free(step) for step in list(op.body.block.ops)[:-1])
    return prod(kinds[0].get_shape()) if len(kinds) == 1 and kinds[0].has_static_shape() and pure else 0


def compute_read_parts(source: Path, directory: Path, *, timeout: float = 120) -> Path:
    """Compute a host operation only where slices read it, and return the new source, or SOURCE if that saves nothing.

    Upstream moves the slices, and its tile-and-fuse computes the operation once for each of them. The sizes of the slices
    are added, so what two slices share counts twice. Another round follows the slices of the operands, and a round that
    fails or computes no less is dropped.
    """
    text = ir.generic_form(source.read_text(), timeout=timeout)  # MLIR prints each name as it reads it, also an escaped one.
    sequence, result, best = directory / "read_parts.mlir", source, None
    handle, mark = "!transform.any_op", "read_in_parts"
    functions = [op for op in ir.parse_stage(text, timeout=timeout).ops if isinstance(op, FuncOp) and op.body.blocks]
    if mark in text or len(functions) != 1 or len(functions[0].body.blocks) != 1:
        return source
    clean = ["    transform.apply_patterns to %function {", *(f"      transform.apply_patterns.{name}" for name in (
        "canonicalization", "tensor.fold_tensor_empty", "tensor.reassociative_reshape_folding",
        "tensor.bubble_up_extract_slice", "tensor.merge_consecutive_insert_extract_slice")), f"    }} : {handle}"]
    sequence.write_text("\n".join([
        "module attributes {transform.with_named_sequence} {",
        f"  transform.named_sequence @__transform_main(%root: {handle} {{transform.readonly}}) {{",
        f'    %function = transform.structured.match ops{{["func.func"]}} attributes {{sym_name = {functions[0].sym_name}}} in %root'
        f" : ({handle}) -> {handle}", *clean,
        f'    %read = transform.structured.match ops{{["linalg.generic"]}} attributes {{{mark}}} in %function'
        f" : ({handle}) -> {handle}",
        f"    transform.foreach %read : {handle} {{", f"    ^bb0(%op: {handle}):",
        f"      transform.structured.fuse_into_containing_op %op into %function : ({handle}, {handle}) -> ({handle}, {handle})",
        "    }", *clean, "    transform.yield", "  }", "}", ""]))
    while True:
        try:
            module = ir.parse(apply_sequence(text, sequence, timeout=timeout))
        except ValueError:
            return result
        block = ir.entry_function(module).body.block
        generics = {op: _elements(op) for op in block.ops if isinstance(op, GenericOp)}
        for op in generics:
            op.attributes.pop(mark, None)
        score = sum(generics.values())
        if best is not None:
            if score >= best:
                return result
            result = directory / "host-parts.mlir"
            result.write_text(ir_text(module))
        best = score
        simplify_host_slices(block)
        chosen = {op: cuts for op, size in generics.items() if size and (cuts := _slices(op.results[0]))
                  and sum(prod(cut.static_sizes.get_values()) for cut in cuts) < size}
        if not chosen:
            return result
        for op, cuts in chosen.items():
            op.attributes[mark] = UnitAttr()
            for cut in cuts:
                if isinstance(cut.source.owner, CollapseShapeOp):
                    _split_slice(cut)
        module.verify()
        text = ir_text(module)
