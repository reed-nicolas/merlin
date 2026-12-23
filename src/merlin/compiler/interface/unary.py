"""Exact unary lane contracts carried as standard parallel Linalg."""

from dataclasses import dataclass

from xdsl.dialects import arith, builtin, func, tensor
from xdsl.dialects.builtin import AffineMapAttr, Float8E4M3FNType, TensorType, bf16, i16, i32
from xdsl.dialects.linalg.attrs import IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineMap

from merlin.common.digest import sha256_bytes
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.compiler.lower.quant.anchored import Scalar
from merlin.contracts.numerics.elementwise import EXACT, PREDICATES, body_row, table_operation


SOURCES = {"transpose_e4m3": Float8E4M3FNType()}  # every other operation reads BF16


@dataclass(frozen=True)
class Unary:
    operation: str
    shape: tuple[int, ...]
    rounding: str = "nearest_even"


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


def emit(source, operation, *, table=None):
    """Build the admitted lane body with no target instructions."""
    if not isinstance(source.type, TensorType) or source.type.element_type != SOURCES.get(operation, bf16):
        raise InterfaceError("a unary lane reads a BF16 tensor, and a transpose reads E4M3 codes")
    shape = source.type.get_shape()
    if len(shape) != 2 or min(shape) <= 0 or not isinstance(source.type.encoding, builtin.NoneAttr):
        raise InterfaceError("unary mapping requires a static rank-two tile")
    if table_operation(operation) != (table is not None):
        raise InterfaceError("a named unary operation needs its table, and no other one takes a table")
    if operation == "transpose_e4m3":
        return _transpose(source)
    block = Block(arg_types=[bf16, bf16])
    b, doc = Scalar(block), None
    if table is None:
        value = _clear_negative(b, block.args[0])
    else:
        if not isinstance(table, bytes) or len(table) != 131072:
            raise InterfaceError("named unary operation needs all BF16 reference words")
        words = builtin.DenseIntOrFPElementsAttr(TensorType(i16, [65536]), builtin.BytesAttr(table))
        data = b.emit(arith.ConstantOp, words)
        bits = b.emit(arith.ExtUIOp, b.emit(arith.BitcastOp, block.args[0], i16), i32)
        index = b.emit(arith.IndexCastOp, bits, builtin.IndexType())
        value = b.emit(arith.BitcastOp, b.emit(tensor.ExtractOp, data, [index], i16), bf16)
        doc = builtin.StringAttr(operation)
    block.add_op(YieldOp(value))
    empty = tensor.EmptyOp([], source.type)
    return empty, GenericOp([source], [empty.tensor], Region(block), [AffineMapAttr(AffineMap.identity(2))] * 2,
                            [IteratorTypeAttr.parallel()] * 2, [source.type], doc=doc)


def _body(types, operation, table=None):
    block = Block(arg_types=types)
    empty, op = emit(block.args[0], operation, table=table)
    block.add_ops((empty, op, func.ReturnOp(op.results[0])))
    return block


def match(block, operation):
    """Check the complete typed computation, allowing only provenance differences."""
    if len(block.args) != 1 or not isinstance(block.last_op, func.ReturnOp) or len(block.last_op.operands) != 1:
        raise InterfaceError("expected a single-input single-result unary body")
    from merlin.compiler.interface.elementwise import lane_graph

    graph, shape = lane_graph(block), block.args[0].type.get_shape()
    if table_operation(operation):
        tables = [op.value.data.data for op in graph.walk() if isinstance(op, arith.ConstantOp)
                  and isinstance(op.value, builtin.DenseIntOrFPElementsAttr)]
        if len(tables) == 1 and ir.same_typed_graph(_body(block.arg_types, operation, tables[0]), graph):
            return TableUnary(operation, shape, sha256_bytes(tables[0]))
        raise InterfaceError("body differs from the named unary operation")
    if ir.same_typed_graph(_body(block.arg_types, operation), graph):
        return Unary(operation, shape, "exact" if operation in EXACT else "nearest_even")
    raise InterfaceError("unary body differs from its declared arithmetic")


def verified_values(module, designs):
    """Admit types from exact unary graphs declared by the selected designs."""
    from merlin.compiler.discovery.elementwise import regions

    selected = [design for design in designs if any(
        body_row(semantics) or set(semantics["operations"]) - PREDICATES.keys()
        for semantics in design.numerics.get("elementwise", {}).values()
    )]
    if not selected:
        return frozenset()
    ops = tuple(ir.entry_function(module).body.block.ops)
    return frozenset(value for design in selected for row in regions(design, ops)
                     if row["parameters"]["elementwise"]["operation"] not in PREDICATES
                     for index in row["ops"] for op in ops[index].walk()
                     for value in (*op.operands, *op.results))
