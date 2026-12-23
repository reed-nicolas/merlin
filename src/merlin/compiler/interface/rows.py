"""Expand a row program into individually verifiable elementwise stages."""

from xdsl.dialects.builtin import TensorType, bf16
from xdsl.ir import SSAValue

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.lanes import emit_lane
from merlin.contracts.numerics.elementwise import validate_row_program


def emit_rows(design, program, *inputs):
    """Bind tensor operands and BF16 words to the inputs of a declared or generated program, on a complete tile."""
    names, stages = program["inputs"], program["stages"]
    validate_row_program(design, names, stages, {row["id"] for row in design.isa["instructions"]})
    if len(inputs) != len(names):
        raise InterfaceError(f"expected {len(names)} row inputs, got {len(inputs)}")
    values = dict(zip(names, inputs, strict=True))
    mappings = {}
    for mapping in design.software["elementwise_mappings"].values():
        if set(mapping["instruction"]) == {"id"}:
            mappings.setdefault(mapping["instruction"]["id"], []).append(mapping)
    ops = []
    for name, instruction, *arguments in stages:
        candidates = mappings.get(instruction, ())
        if len(candidates) != 1:
            raise InterfaceError(f"{instruction}: expected one complete tile mapping")
        mapping, = candidates
        semantics = design.numerics["elementwise"][mapping["semantics"]]
        args = [values[v] if isinstance(v, str) else v for v in arguments]
        tile = TensorType(bf16, (mapping["max_rows"], mapping["columns"]))
        if not any(isinstance(v, SSAValue) for v in args) or not all(
                0 <= v <= 65535 if type(v) is int else isinstance(v, SSAValue) and v.type == tile for v in args):
            raise InterfaceError(f"{instruction}: expected a complete BF16 tile and valid lane operands")
        if semantics.get("reads") == "row":
            # No padding participates when the input spans a complete tile.
            if len(args) != 2 or type(args.pop()) is not int:
                raise InterfaceError("expected a literal reduction padding word")
        empty, stage = emit_lane(semantics, *args)
        ops.extend((empty, stage))
        values[name] = stage.results[0]
    return ops
