"""Static moves of one element type into tiles, read as the source element that each result element copies."""

from dataclasses import dataclass
from hashlib import sha256
from math import prod

import numpy as np
from xdsl.dialects import arith, builtin, func, tensor
from xdsl.dialects.linalg.ops import GenericOp, TransposeOp, YieldOp
from xdsl.ir.affine import AffineMap

from . import InterfaceError

SETUP = (arith.ConstantOp, tensor.SplatOp, tensor.EmptyOp)
VIEWS = (tensor.CollapseShapeOp, tensor.ExpandShapeOp, tensor.ExtractSliceOp, tensor.InsertSliceOp, tensor.ConcatOp,
         TransposeOp)


@dataclass(frozen=True)
class Moves:
    element: str
    inputs: tuple[tuple[int, ...], ...]
    results: tuple[tuple[int, ...], ...]
    sha256: str  # of the source numbers of every result, as little-endian i32


def copies(op):
    """A generic that yields its one input unchanged reads it at the coordinates of its affine map."""
    return (isinstance(op, GenericOp) and op.library_call is None and len(op.inputs) == len(op.outputs) == 1
            and len(op.results) == 1 and len(op.body.block.ops) == 1 and isinstance(op.body.block.last_op, YieldOp)
            and tuple(op.body.block.last_op.operands) == (op.body.block.args[0],)
            and all(kind.data.value == "parallel" for kind in op.iterator_types)
            and op.indexing_maps.data[1].data == AffineMap.identity(len(op.iterator_types)))


def is_move(op):
    return (isinstance(op, VIEWS) or copies(op)) and all(
        isinstance(value.type, builtin.TensorType) and value.type.has_static_shape()
        and value.type.element_type == op.results[0].type.element_type for value in (*op.operands, *op.results))


def _setup(op, env):
    shape = op.results[0].type.get_shape() if isinstance(op.results[0].type, builtin.TensorType) else ()
    if isinstance(op, tensor.EmptyOp):
        return np.full(shape, -1)
    if isinstance(op, tensor.SplatOp):
        return np.full(shape, env[id(op.operands[0])])
    words = op.value.get_values() if isinstance(op.value, builtin.DenseIntOrFPElementsAttr) else [op.value.value.data]
    if any(str(float(word)) != "0.0" for word in words):
        raise InterfaceError("a static move fills only with positive zero")
    return np.zeros(shape, np.int64)


def _copy(op, source):
    shape = op.results[0].type.get_shape()
    dims = np.indices(shape)
    index = tuple(np.broadcast_to(expr.eval(dims, ()), shape) for expr in op.indexing_maps.data[0].data.results)
    if len(index) != source.ndim or any(part.min() < 0 or part.max() >= size
                                       for part, size in zip(index, source.shape, strict=True)):
        raise InterfaceError("a static move reads outside its source")
    return source[index]


def trace(block):
    """For each result, number the source element that every element copies.

    The elements of all inputs are numbered from 1, in order. Zero stands for a constant positive zero.
    """
    from merlin.verification.reference import ReferenceError, evaluate_op

    if not isinstance(block.last_op, func.ReturnOp) or not block.args:
        raise InterfaceError("static moves need an input and a return")
    element = block.args[0].type.element_type
    if any(value.type.element_type != element for value in block.args):
        raise InterfaceError("static moves keep one element type")
    env, first = {}, 1
    for value in block.args:
        shape = value.type.get_shape()
        env[id(value)] = np.arange(first, first + prod(shape)).reshape(shape)
        first += prod(shape)
    for op in block.ops:
        if op is block.last_op:
            break
        if isinstance(op, SETUP):
            env[id(op.results[0])] = _setup(op, env)
            continue
        if not is_move(op) or op.results[0].type.element_type != element:
            raise InterfaceError(f"{op.name} is not a static move of the source element type")
        if min(getattr(getattr(op, "static_offsets", None), "get_values", tuple)(), default=0) < 0:
            raise InterfaceError(f"{op.name} is not a static move: it has a negative or dynamic offset")
        try:
            env[id(op.results[0])] = _copy(op, env[id(op.inputs[0])]) if copies(op) else evaluate_op(op, env)[0]
        except (ReferenceError, ValueError) as error:
            raise InterfaceError(f"{op.name} is not a static move: {error}") from error
    maps = [env[id(value)] for value in block.last_op.operands]
    if not maps or any((numbers < 0).any() for numbers in maps):
        raise InterfaceError("a static move returns elements that nothing wrote")
    return maps


def recognize(block, maps=None):
    maps = trace(block) if maps is None else maps
    digest = sha256(b"".join(numbers.astype("<i4").tobytes() for numbers in maps)).hexdigest()
    return Moves(str(block.args[0].type.element_type), tuple(tuple(value.type.get_shape()) for value in block.args),
                 tuple(numbers.shape for numbers in maps), digest)


def reorders(maps):
    """Whether some row of a tile joins elements that do not follow each other in a source."""
    return any(((np.diff(m) != 1) & (m[..., 1:] > 0) & (m[..., :-1] > 0)).any() for m in maps)


def elements(design, name):
    from .tiles import _element

    row = design.software.get("move_mappings", {}).get(name)
    if row is None:
        raise InterfaceError("a move dispatch requires a declared move mapping")
    return {str(_element(design.numerics["formats"][key])) for key in row["formats"]}


def mapping(design, name, moves):
    """Bind the moves to a declaration of the design."""
    if moves.element not in elements(design, name):
        raise InterfaceError("the element type of the moves is not declared by the mapping")
    declared = design.software["move_mappings"][name]
    if any(shape != tuple(declared["tile"]) for shape in moves.results):
        raise InterfaceError("a move dispatch returns complete tiles of its mapping")
    return declared
