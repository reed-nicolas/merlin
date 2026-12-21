"""Outline a registered pure operation whose full tensor signature the design binds."""

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter
from xdsl.traits import Pure

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError
from merlin.contracts.isa.policy import forbidden, refuse


def verify(op, design, mapping):
    spec = design.software.get("authored_mappings", {}).get(mapping)
    if not spec or ir.op_name(op) != spec["operation"]:
        raise InterfaceError("undeclared authored operation")
    if op.regions or op.successors or op.properties or len(op.operands) != 1:
        raise InterfaceError("expected one dense operand and no nested computation")
    attrs = {k: v for k, v in op.attributes.items()
             if not k.startswith("prov.") and k not in ("op_name__", "m2m.fx_node", "m2m.schema")}
    if attrs != {k: builtin.StringAttr(v) for k, v in spec["attributes"].items()}:
        raise InterfaceError("authored attributes differ from the selected contract")
    if not all(isinstance(t, builtin.TensorType) and isinstance(t.encoding, builtin.NoneAttr)
               for t in (*op.operand_types, *op.result_types)):
        raise InterfaceError("authored operation requires dense tensors")
    source = op.operands[0].type
    shape = source.get_shape()
    if not shape or min(shape) <= 0 or str(source.element_type) != spec["input"]:
        raise InterfaceError("authored operand differs from the selected contract")
    expected = []
    for element, axes in spec["results"]:
        if type(axes) is not int or not 0 <= axes <= len(shape):
            raise InterfaceError("invalid number of trailing reduction axes")
        expected.append((element, shape[:len(shape) - axes] + (1,) * axes))
    if not expected or [(str(t.element_type), t.get_shape()) for t in op.result_types] != expected:
        raise InterfaceError("authored results differ from the selected contract")
    if set(spec["instructions"]) - {row["id"] for row in design.isa["instructions"]}:
        raise InterfaceError("authored mapping refers to unknown instructions")
    refuse(forbidden(design), spec["instructions"], what=mapping)


def materialize(module, designs):
    from merlin.compiler.placement.outlined import insert

    units = {}
    for op in list(ir.entry_function(module).body.block.ops):
        matches = [(d, name) for d in designs for name, row in d.software.get("authored_mappings", {}).items()
                   if row["operation"] == ir.op_name(op)]
        if not matches:
            continue
        if len(matches) != 1 or not op.has_trait(Pure, value_if_unregistered=False):
            raise InterfaceError("expected a unique binding for a registered pure operation")
        (design, mapping), = matches
        verify(op, design, mapping)
        units[design.name] = design.sha256
        body = Block(arg_types=op.operand_types)
        clone = op.clone(dict(zip(op.operands, body.args, strict=True)))
        body.add_ops([clone, func.ReturnOp(*clone.results)])
        empty = builtin.DenseArrayBase.from_list(builtin.i64, [])
        attrs = dict(kind=builtin.StringAttr("authored"), mapping=builtin.StringAttr(mapping),
                     unit=builtin.StringAttr(design.name), resident=empty, resident_results=empty,
                     sites=op.attributes.get("prov.original_sites", builtin.ArrayAttr([])))
        Rewriter.replace_op(op, insert(module, op.operands, list(op.result_types), Region(body), attrs))
    return units


def verify_body(dispatch, design):
    block = dispatch.block
    op = block.first_op
    attrs = dispatch.attributes
    if (set(attrs) != {"kind", "mapping", "unit", "resident", "resident_results", "sites"}
            or any(attrs[key].get_values() for key in ("resident", "resident_results"))
            or op.next_op is not block.last_op or tuple(op.operands) != block.args
            or tuple(block.last_op.operands) != tuple(op.results) or op.regions or op.successors
            or attrs["sites"] != op.attributes.get("prov.original_sites", builtin.ArrayAttr([]))):
        raise InterfaceError("authored body must return the original operation results in order")
    if design is not None:
        verify(op, design, dispatch.mapping)
