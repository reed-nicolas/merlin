"""Exact unary lane contracts carried as standard parallel Linalg."""

from dataclasses import dataclass
from functools import reduce
from itertools import product

from xdsl.dialects import arith, builtin, func, math, tensor
from xdsl.dialects.builtin import AffineMapAttr, Float8E4M3FNType, TensorType, bf16, f32, i8, i16, i32
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.common.digest import sha256_bytes
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.lower.quant.anchored import Scalar
from merlin.contracts.numerics.elementwise import EXACT, PREDICATES, ROWS, UNARY, table_operation


RESULTS = {"clear_negative_bf16": bf16, "scaled_e4m3_rne": Float8E4M3FNType(),
           "exponent_scaled_e4m3_rne": Float8E4M3FNType()}
SOURCES = {"transpose_e4m3": Float8E4M3FNType(), "power_of_two_bf16": i32}  # every other operation reads BF16
CELL = TensorType(i32, (1, 1))


@dataclass(frozen=True)
class Unary:
    operation: str
    shape: tuple[int, ...]
    scale_code: int | None = None
    rounding: str = "nearest_even"
    nan: int | None = None
    exponent: tuple[int, int] | None = None
    offset: int = 0


@dataclass(frozen=True)
class TableUnary:
    operation: str
    shape: tuple[int, ...]
    sha256: str
    rounding: str = "table"


def _clear_negative(b, lane):
    bits = b.emit(arith.BitcastOp, lane, i16)
    zero = b.constant(0, i16)
    negative = b.emit(arith.CmpiOp, bits, zero, "slt")
    return b.emit(arith.BitcastOp, b.emit(arith.SelectOp, negative, zero, bits), bf16)


def _pack(b, lane, scale):
    c, e = b.constant, b.emit
    bits = e(arith.ExtUIOp, e(arith.BitcastOp, lane, i16), i32)
    exponent = e(arith.AndIOp, e(arith.ShRUIOp, bits, c(7)), c(255))
    fraction = e(arith.AndIOp, bits, c(127))
    sign = e(arith.AndIOp, e(arith.ShRUIOp, bits, c(8)), c(128))
    q = e(arith.ShRUIOp, e(arith.OrIOp, fraction, c(128)), c(4))
    guard = e(arith.AndIOp, e(arith.ShRUIOp, fraction, c(3)), c(1))
    sticky_or_odd = e(arith.OrIOp, e(arith.AndIOp, fraction, c(7)), e(arith.AndIOp, q, c(1)))
    tie = e(arith.ExtUIOp, e(arith.CmpiOp, sticky_or_odd, c(0), "ne"), i32)
    q = e(arith.AddiOp, q, e(arith.AndIOp, guard, tie))
    carry = e(arith.ExtUIOp, e(arith.CmpiOp, q, c(16), "eq"), i32)
    mantissa = e(arith.AndIOp, q, c(7))
    adjusted = e(arith.AddiOp, e(arith.SubiOp, exponent, c(scale) if type(scale) is int else scale), carry)
    magnitude = e(arith.OrIOp, e(arith.ShLIOp, e(arith.AddiOp, adjusted, c(7)), c(3)), mantissa)
    magnitude = e(arith.MinSIOp, magnitude, c(126))
    special = e(arith.CmpiOp, exponent, c(255), "eq")
    magnitude = e(arith.SelectOp, special, c(126), magnitude)
    invalid = e(arith.OrIOp, e(arith.CmpiOp, exponent, c(0), "eq"),
                e(arith.AndIOp, special, e(arith.CmpiOp, fraction, c(0), "ne")))
    underflow = e(arith.AndIOp, e(arith.CmpiOp, exponent, c(255), "ne"),
                  e(arith.CmpiOp, adjusted, c(-6), "slt"))
    code = e(arith.SelectOp, e(arith.OrIOp, invalid, underflow), c(0), e(arith.OrIOp, sign, magnitude))
    return e(arith.BitcastOp, e(arith.TruncIOp, code, i8), RESULTS["scaled_e4m3_rne"])


def _peak_exponent(source, seed=None, offset=0):
    """Reduce a tile to floor(log2) of its largest finite magnitude plus an offset, or the least i32 if it has none.

    A seed starts the reduction in place of the least i32, so a chain of tiles returns their common maximum.
    """
    if seed is not None and seed.type != CELL:
        raise InterfaceError("a peak exponent seed is one signed tile exponent")
    least = arith.ConstantOp(builtin.DenseIntOrFPElementsAttr(CELL, builtin.BytesAttr(b"\0\0\0\x80")))
    block = Block(arg_types=[bf16, i32])
    b = Scalar(block)
    c, e = b.constant, b.emit
    magnitude = e(arith.AndIOp, e(arith.ExtUIOp, e(arith.BitcastOp, block.args[0], i16), i32), c(0x7fff))
    field = e(arith.ShRUIOp, magnitude, c(7))
    # A subnormal has its leading one below bit 7, at bit 31 less the leading zeros.
    leading = e(arith.SubiOp, c(offset - 102), e(math.CountLeadingZerosOp, magnitude))
    value = e(arith.SelectOp, e(arith.CmpiOp, field, c(0), "eq"), leading, e(arith.SubiOp, field, c(127 - offset)))
    absent = e(arith.OrIOp, e(arith.CmpiOp, field, c(255), "eq"), e(arith.CmpiOp, magnitude, c(0), "eq"))
    value = e(arith.SelectOp, absent, c(-1 << 31), value)
    block.add_op(YieldOp(e(arith.MaxSIOp, block.args[1], value)))
    maps = [AffineMapAttr(AffineMap.identity(2)), AffineMapAttr(AffineMap.from_callable(lambda i, j: (0, 0)))]
    return None if seed is not None else least, GenericOp(
        [source], [least.result if seed is None else seed], Region(block), maps,
        [IteratorTypeAttr.reduction()] * 2, [CELL])


def _power_of_two(exponents, result):
    """Fill a tile with 2 to the sum of two exponents, rounded once to BF16. The least i32 marks no value and adds 0."""
    if (any(value.type != CELL for value in exponents) or not isinstance(result, TensorType)
            or result.element_type != bf16 or len(result.get_shape()) != 2):
        raise InterfaceError("a power of two reads signed tile exponents and fills a BF16 tile")
    empty = tensor.EmptyOp([], result)
    block = Block(arg_types=[i32, i32, bf16])
    b = Scalar(block)
    c, e = b.constant, b.emit
    terms = [e(arith.SelectOp, e(arith.CmpiOp, x, c(-1 << 31), "eq"), c(0), x) for x in block.args[:2]]
    # Beyond these limits the result is zero or infinity. Within them each half is a normal f32 power of two.
    total = e(arith.MinSIOp, e(arith.MaxSIOp, e(arith.AddiOp, *terms), c(-252)), c(254))
    half = e(arith.ShRSIOp, total, c(1))
    powers = [e(arith.BitcastOp, e(arith.ShLIOp, e(arith.AddiOp, x, c(127)), c(23)), f32)
              for x in (half, e(arith.SubiOp, total, half))]
    block.add_op(YieldOp(e(arith.TruncFOp, e(arith.MulfOp, *powers), bf16)))
    origin = AffineMapAttr(AffineMap.from_callable(lambda i, j: (0, 0)))
    return empty, GenericOp(exponents, [empty.tensor], Region(block),
                            [origin, origin, AffineMapAttr(AffineMap.identity(2))],
                            [IteratorTypeAttr.parallel()] * 2, [result])


def _row(source, operation, nan):
    _, width = source.type.get_shape()
    if width & (width - 1):
        raise InterfaceError("expected a power-of-two row width")
    empty = tensor.EmptyOp([], source.type)
    block = Block(arg_types=[bf16] * (width + 1))
    b = Scalar(block)
    e = b.emit
    if operation == "row_sum_f32_tree_broadcast":
        level = [e(arith.ExtFOp, x, f32) for x in block.args[:-1]]
        while len(level) > 1:
            level = [e(arith.AddfOp, x, y) for x, y in zip(level[::2], level[1::2], strict=True)]
        total, = level
        invalid = e(arith.CmpfOp, total, total, "uno")
        value = e(arith.SelectOp, invalid, e(arith.BitcastOp, b.constant(nan, i16), bf16),
                  e(arith.TruncFOp, total, bf16))
    else:
        shift, mask = b.constant(15, i16), b.constant(0x7fff, i16)

        def ordered(bits):
            # Flip the low 15 bits of negatives. This is its own inverse.
            sign = e(arith.ShRSIOp, bits, shift)
            return e(arith.XOrIOp, bits, e(arith.AndIOp, sign, mask))

        keys = [ordered(e(arith.BitcastOp, x, i16)) for x in block.args[:-1]]
        peak = reduce(lambda x, y: e(arith.MaxSIOp, x, y), keys)
        value = e(arith.BitcastOp, ordered(peak), bf16)
    block.add_op(YieldOp(value))
    maps = [AffineMapAttr(AffineMap.from_callable(lambda i, j: (i, k))) for k in range(width)]
    return empty, GenericOp([source] * width, [empty.tensor], Region(block),
                            [*maps, AffineMapAttr(AffineMap.identity(2))],
                            [IteratorTypeAttr.parallel()] * 2, [source.type])


def _transpose(source):
    """Element (j, i) of the result is element (i, j) of the source. Every code keeps its byte."""
    element = source.type.element_type
    result = TensorType(element, source.type.get_shape()[::-1])
    empty = tensor.EmptyOp([], result)
    block = Block(arg_types=[element, element])
    block.add_op(YieldOp(block.args[0]))
    maps = [AffineMapAttr(AffineMap.from_callable(lambda i, j: (j, i))), AffineMapAttr(AffineMap.identity(2))]
    return empty, GenericOp([source], [empty.tensor], Region(block), maps,
                            [IteratorTypeAttr.parallel()] * 2, [result])


def emit(source, operation, *, scale_code=None, table=None, exponent=None, nan=None, limits=None, offset=0,
         result=None):
    """Build the admitted lane body with no target instructions. A power of two also needs the type of its result."""
    if not isinstance(source.type, TensorType) or source.type.element_type != SOURCES.get(operation, bf16):
        raise InterfaceError("a unary lane reads a BF16 tensor, and a transpose reads E4M3 codes")
    shape = source.type.get_shape()
    if len(shape) != 2 or min(shape) <= 0 or not isinstance(source.type.encoding, builtin.NoneAttr):
        raise InterfaceError("unary mapping requires a static rank-two tile")
    if operation == "transpose_e4m3":
        if any(value is not None for value in (scale_code, table, exponent, nan)):
            raise InterfaceError("a tile transpose takes no parameter")
        return _transpose(source)
    if operation == "power_of_two_bf16":
        return _power_of_two([source, source if exponent is None else exponent], result)
    live = operation == "exponent_scaled_e4m3_rne"
    if exponent is not None and not live and operation != "finite_peak_exponent":
        raise InterfaceError("only the live E4M3 conversion and the peak exponent take an exponent operand")
    if table_operation(operation):
        if not isinstance(table, bytes) or len(table) != 131072 or scale_code is not None:
            raise InterfaceError("named unary operation needs all BF16 reference words")
        block = Block(arg_types=[bf16, bf16])
        e = Scalar(block).emit
        words = builtin.DenseIntOrFPElementsAttr(TensorType(i16, [65536]), builtin.BytesAttr(table))
        data = e(arith.ConstantOp, words)
        bits = e(arith.ExtUIOp, e(arith.BitcastOp, block.args[0], i16), i32)
        index = e(arith.IndexCastOp, bits, builtin.IndexType())
        block.add_op(YieldOp(e(arith.BitcastOp, e(tensor.ExtractOp, data, [index], i16), bf16)))
        empty = tensor.EmptyOp([], source.type)
        return empty, GenericOp([source], [empty.tensor], Region(block),
                                [AffineMapAttr(AffineMap.identity(2))] * 2,
                                [IteratorTypeAttr.parallel()] * 2, [source.type], doc=builtin.StringAttr(operation))
    if table is not None:
        raise InterfaceError("unexpected unary table")
    if operation in ROWS and scale_code is None:
        return _row(source, operation, nan)
    if operation == "finite_peak_exponent" and scale_code is None:
        return _peak_exponent(source, exponent, offset)
    if operation == "scaled_e4m3_rne":
        if type(scale_code) is not int or not 0 <= scale_code <= 255:
            raise InterfaceError("scaled E4M3 conversion requires an explicit E8M0 byte")
    elif live:
        if scale_code is not None or exponent is None or exponent.type != CELL:
            raise InterfaceError("live E4M3 conversion requires one signed tile exponent")
        if limits is None:
            raise InterfaceError(f"{operation}: the design names no exponent range")
    elif operation != "clear_negative_bf16" or scale_code is not None:
        raise InterfaceError("invalid unary operation or scale parameter")
    element = RESULTS[operation]
    result = TensorType(element, shape)
    empty = tensor.EmptyOp([], result)
    block = Block(arg_types=[bf16, *[i32] * live, element])
    builder = Scalar(block)
    if live:
        # The scale saturates at the limits of the design. The exponent operand itself is not changed.
        low, high = map(builder.constant, limits)
        clamped = builder.emit(arith.MinSIOp, builder.emit(arith.MaxSIOp, block.args[1], low), high)
        value = _pack(builder, block.args[0], builder.emit(arith.AddiOp, clamped, builder.constant(127)))
    else:
        value = (_clear_negative(builder, block.args[0]) if scale_code is None
                 else _pack(builder, block.args[0], min(scale_code, 254)))
    block.add_op(YieldOp(value))
    identity = AffineMapAttr(AffineMap.identity(2))
    origin = AffineMapAttr(AffineMap.from_callable(lambda i, j: (0, 0)))
    generic = GenericOp([source, *[exponent] * live], [empty.tensor], Region(block),
                        [identity, *[origin] * live, identity],
                        [IteratorTypeAttr.parallel()] * 2, [result])
    return empty, generic


def _body(types, operation, scale, table=None, **parameters):
    block = Block(arg_types=types)
    exponent = block.args[1] if len(block.args) > 1 else None
    empty, op = emit(block.args[0], operation, scale_code=scale, table=table, exponent=exponent,
                     **parameters)
    block.add_ops((*[empty] * (empty is not None), op, func.ReturnOp(op.results[0])))
    return block


def _literals(graph, kind):
    """Return the integer literals on the right of each operation of one kind."""
    return dict.fromkeys(op.rhs.owner.value.value.data for op in graph.walk()
                         if isinstance(op, kind) and isinstance(op.rhs.owner, arith.ConstantOp)
                         and isinstance(op.rhs.owner.value, builtin.IntegerAttr))


def match(block, operation):
    """Check the complete typed computation, allowing only provenance differences."""
    exponents = {"exponent_scaled_e4m3_rne": (1,), "finite_peak_exponent": (0, 1),
                 "power_of_two_bf16": (0, 1)}.get(operation, (0,))
    if (len(block.args) - 1 not in exponents or not isinstance(block.last_op, func.ReturnOp)
            or len(block.last_op.operands) != 1):
        raise InterfaceError("expected a single-input single-result unary body")
    from merlin.compiler.interface.elementwise import lane_graph, nan_words

    typ = block.last_op.operands[0].type if operation == "power_of_two_bf16" else block.args[0].type
    # A row body holds at most five operations for each lane it reads.
    graph = lane_graph(block, budget=80 + 5 * typ.get_shape()[-1]
                       if operation in ROWS and isinstance(typ, TensorType) else 80)
    if table_operation(operation):
        tables = [op.value.data.data for op in graph.walk() if isinstance(op, arith.ConstantOp)
                  and isinstance(op.value, builtin.DenseIntOrFPElementsAttr)]
        if len(tables) == 1 and ir.same_typed_graph(_body(block.arg_types, operation, None, tables[0]), graph):
            return TableUnary(operation, block.args[0].type.get_shape(), sha256_bytes(tables[0]))
        raise InterfaceError("body differs from the named unary operation")
    candidates = _literals(graph, arith.SubiOp) if operation == "scaled_e4m3_rne" else [None]
    limits = (product(_literals(graph, arith.MaxSIOp), _literals(graph, arith.MinSIOp))
              if operation == "exponent_scaled_e4m3_rne" else [None])
    nans = nan_words(graph) if operation == "row_sum_f32_tree_broadcast" else [None]
    offsets = ([127 - bias for bias in _literals(graph, arith.SubiOp) if 0 <= bias <= 254]
               if operation == "finite_peak_exponent" else [0])
    for scale, nan, exponent, offset in product(candidates, nans, limits, offsets):
        if scale is not None and not 0 <= scale <= 254:
            continue
        expected = _body(block.arg_types, operation, scale, nan=nan, limits=exponent, offset=offset, result=typ)
        if ir.same_typed_graph(expected, graph):
            return Unary(operation, typ.get_shape(), scale, "exact" if operation in EXACT else "nearest_even", nan,
                         exponent, offset)
    raise InterfaceError("unary body differs from its declared arithmetic")


def verified_values(module, designs):
    """Admit types from exact unary graphs declared by the selected designs."""
    from merlin.compiler.discovery.elementwise import regions

    selected = [design for design in designs if any(
        semantics["rounding"] == "table" or set(semantics["operations"]) & UNARY
        for semantics in design.numerics.get("elementwise", {}).values()
    )]
    if not selected:
        return frozenset()
    ops = tuple(ir.entry_function(module).body.block.ops)
    return frozenset(value for design in selected for row in regions(design, ops)
                     if row["parameters"]["elementwise"]["operation"] not in PREDICATES
                     for index in row["ops"] for op in ops[index].walk()
                     for value in (*op.operands, *op.results))
