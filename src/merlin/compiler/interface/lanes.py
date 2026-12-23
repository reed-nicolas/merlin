"""Build and recognize the lanes whose arithmetic a design supplies as MLIR text."""

from dataclasses import dataclass
from functools import lru_cache

from xdsl.dialects import arith, builtin, func, math, tensor
from xdsl.dialects.builtin import AffineMapAttr, IntegerAttr, StringAttr, TensorType, bf16, i16
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap
from xdsl.utils.exceptions import ParseError, VerifyException

from merlin.common.digest import sha256_text
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.lower.quant.anchored import Scalar
from merlin.contracts.numerics.elementwise import body_row, reference_table

# One BF16 operation in f32, rounded once, with the NaN word of the design.
ROUNDED = """func.func @lane(%x: bf16, %y: bf16) -> bf16 {{
  %wide_x = arith.extf %x : bf16 to f32
  %wide_y = arith.extf %y : bf16 to f32
  %value = arith.{op} %wide_x, %wide_y : f32
  %invalid = arith.cmpf uno, %value, %value : f32
  %word = arith.constant {nan} : i16
  %nan = arith.bitcast %word : i16 to bf16
  %rounded = arith.truncf %value : f32 to bf16
  %result = arith.select %invalid, %nan, %rounded : bf16
  func.return %result : bf16
}}"""


@dataclass(frozen=True)
class Lane:
    operation: str
    shape: tuple[int, ...]
    rounding: str
    sha256: str
    nan: int | None = None
    immediate_bits: int | None = None
    immediate_index: int | None = None


def _require(condition, message):
    if not condition:
        raise InterfaceError(message)


def body_text(row):
    """The arithmetic of a row, from the design or, for one IEEE operation, from its NaN word."""
    if "nan" in row:
        operation, = row["operations"]
        return ROUNDED.format(op={"add": "addf", "multiply": "mulf"}[operation], nan=row["nan"])
    return row["body"]


@lru_cache(maxsize=256)
def _function(text):
    """Parse one pure scalar function. Nothing else may be a lane body."""
    try:
        module = ir.parse(text)
        module.verify()
    except (ParseError, VerifyException) as error:
        raise InterfaceError(f"lane body is not valid MLIR: {error}") from error
    function = module.body.block.first_op
    _require(isinstance(function, func.FuncOp) and function.next_op is None and len(function.body.blocks) == 1
             and isinstance(function.body.block.last_op, func.ReturnOp) and len(function.function_type.outputs) == 1,
             "a lane body is one function with one block and one result")
    pure = {*arith.Arith.operations, *math.Math.operations}
    _require(all(type(op) in pure for op in tuple(function.body.block.ops)[:-1])
             and not any(isinstance(value.type, builtin.ShapedType) for op in function.body.block.ops
                         for value in op.operands),
             "a lane body holds only scalar arith and math operations")
    for op in function.body.block.ops:
        for value in op.results:
            value.name_hint = None  # The names of the text would follow its values into every lane.
    return function


def lane_types(row):
    """The scalar argument types of a row that has a body."""
    return _function(body_text(row)).function_type.inputs.data if body_row(row) else ()


def _inline(block, function, operands, immediate):
    """Clone the function into a region. A literal word is set up first, and an integer literal at its use."""
    builder, values = Scalar(block), {}
    for argument, operand in zip(function.body.block.args, operands, strict=True):
        if type(operand) is not int:
            values[argument] = operand
        elif argument.type == bf16:
            _require(0 <= operand <= 0xffff, "invalid BF16 literal")
            values[argument] = builder.emit(arith.BitcastOp, builder.constant(operand, i16), bf16)
        else:
            _require(immediate is not None and immediate[0] <= operand <= immediate[1],
                     "a literal operand is outside the range that the design declares")
    ops = tuple(function.body.block.ops)
    for op in ops[:-1]:
        for argument, operand in zip(function.body.block.args, operands, strict=True):
            if argument in op.operands and argument not in values:
                values[argument] = builder.constant(operand, argument.type)
        block.add_op(op.clone(values))
    block.add_op(YieldOp(values[ops[-1].operands[0]]))


def emit_body(row, *operands):
    """Apply the body of a row to tensors and literal words. Return the initial value, if any, and the lane."""
    function = _function(body_text(row))
    types, (result,) = function.function_type.inputs.data, function.function_type.outputs.data
    reads, tensors = row.get("reads", "lane"), [v for v in operands if type(v) is not int]
    _require(tensors and all(isinstance(v.type, TensorType) and isinstance(v.type.encoding, builtin.NoneAttr)
                             for v in tensors), "a lane reads dense tensors")
    shape = next((v.type.get_shape() for v in tensors if len(v.type.get_shape()) == 2), ())
    _require(shape and min(shape) > 0, "a lane reads a static rank-two tile")
    identity, origin = AffineMap.identity(2), AffineMap.from_callable(lambda i, j: (0, 0))
    source, setup, doc = tensors[0], None, None
    if reads == "row":
        tensors = operands = [source] * shape[1]
        maps = [AffineMap.from_callable(lambda i, j: (i, k)) for k in range(shape[1])]
    elif reads == "tile":
        initial = TensorType(result, (1, 1))
        if len(operands) == 1:
            setup = arith.ConstantOp(builtin.DenseIntOrFPElementsAttr.from_list(initial, [row["initial"]]))
            operands = (source, setup.result)
        _require(len(operands) == 2 and type(operands[1]) is not int and operands[1].type == initial,
                 "a tile reduction starts from one word of its result type")
        tensors, maps = [source], [identity]
    else:
        broadcast = {shape: identity, shape[1:]: AffineMap.from_callable(lambda i, j: (j,)), (1, 1): origin}
        maps = [broadcast.get(v.type.get_shape()) for v in tensors]
        _require(None not in maps, "expected a tile and a matching tile, row, or single word")
        operation, = row["operations"]
        if types == (bf16, bf16) and (operation != "add" or len(tensors) == 1 or operands[0] is operands[1]):
            doc = StringAttr(operation)
    _require(len(operands) == len(types) and all(type(v) is int or v.type.element_type == t
                                                 for v, t in zip(operands, types)),
             "lane operands differ from the arguments of the declared body")
    kind = IteratorTypeAttr.parallel()
    if reads == "tile":
        output, maps, kind = operands[1], [*maps, origin], IteratorTypeAttr.reduction()
    else:
        setup = tensor.EmptyOp([], TensorType(result, shape))
        output, maps = setup.tensor, [*maps, identity]
    block = Block(arg_types=[*(v.type.element_type for v in tensors), result])
    arguments = iter(block.args)
    _inline(block, function, [v if type(v) is int else next(arguments) for v in operands], row.get("immediate"))
    return setup, GenericOp(tensors, [output], Region(block), [AffineMapAttr(m) for m in maps], [kind] * 2,
                            [output.type], doc=doc)


def emit_lane(row, *operands):
    """Build the lane that one ``NUMERICS.elementwise`` row declares."""
    from merlin.compiler.interface.unary import emit

    if body_row(row):
        return emit_body(row, *operands)
    operation, = row["operations"]
    source, = operands
    return emit(source, operation, table=reference_table(row) if row["rounding"] == "table" else None)


def _candidate(row, types, positions, literal=0):
    block = Block(arg_types=types)
    setup, op = emit_body(row, *(literal if p is None else block.args[p] for p in positions))
    block.add_ops([*[setup] * (setup is not None), op, func.ReturnOp(op.results[0])])
    return block


def match(block, row):
    """Recognize a computation that equals the body of one row, allowing only provenance differences."""
    from merlin.compiler.interface.elementwise import lane_graph

    types, arity = list(block.arg_types), len(_function(body_text(row)).function_type.inputs)
    forms = [tuple(range(len(types)))]
    if row.get("reads", "lane") == "lane" and (len(types), arity) == (1, 2):
        forms = [(0, 0), (None, 0), (0, None)]
    low = row.get("immediate", (0,))[0]
    graph = None
    for form in forms:
        try:
            expected = _candidate(row, types, form, low)
        except InterfaceError:
            continue
        if graph is None:
            graph = lane_graph(block, budget=2 * len(tuple(expected.walk())))
        literal = None
        if None in form:
            # The first constant that differs can only be the literal.
            literal = next((b.value.value.data for a, b in zip(expected.walk(), graph.walk())
                            if isinstance(a, arith.ConstantOp) and isinstance(b, arith.ConstantOp) and a.value != b.value
                            and isinstance(b.value, IntegerAttr)), low)
            literal = literal & 0xffff if "immediate" not in row else literal
            try:
                expected = _candidate(row, types, form, literal)
            except InterfaceError:
                continue
        if ir.same_typed_graph(expected, graph):
            operation, = row["operations"]
            return Lane(operation, block.args[0].type.get_shape(), row["rounding"], sha256_text(body_text(row)),
                        row.get("nan"), literal, form.index(None) if None in form else None)
    raise InterfaceError("lane body differs from its declared arithmetic")
