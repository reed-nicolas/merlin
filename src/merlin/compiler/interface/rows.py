"""Expand a design's row program into individually verifiable elementwise stages."""

from xdsl.dialects.builtin import TensorType, bf16
from xdsl.ir import SSAValue

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.elementwise import emit_binary
from merlin.compiler.interface.unary import emit
from merlin.contracts.numerics.elementwise import BINARY, BROADCAST, reference_table


def emit_rows(design, program, *inputs):
    """Bind tensor operands and BF16 words in declaration order on a complete tile."""
    spec = design.software.get("row_programs", {}).get(program)
    if spec is None or len(inputs) != len(spec["inputs"]):
        raise InterfaceError(f"{program}: unknown row program or wrong input count")
    values = dict(zip(spec["inputs"], inputs, strict=True))
    mappings = {}
    for mapping in design.software["elementwise_mappings"].values():
        if "result_shape" not in mapping and set(mapping["instruction"]) == {"id"}:
            mappings.setdefault(mapping["instruction"]["id"], []).append(mapping)
    ops = []
    for name, instruction, *arguments in spec["stages"]:
        candidates = mappings.get(instruction, ())
        if len(candidates) != 1:
            raise InterfaceError(f"{instruction}: expected one complete tile mapping")
        mapping, = candidates
        semantics = design.numerics["elementwise"][mapping["semantics"]]
        operation, = semantics["operations"]
        args = [values[v] if isinstance(v, str) else v for v in arguments]
        tile = TensorType(bf16, (mapping["max_rows"], mapping["columns"]))
        if not any(isinstance(v, SSAValue) for v in args) or not all(
                0 <= v <= 65535 if type(v) is int else isinstance(v, SSAValue) and v.type == tile for v in args):
            raise InterfaceError(f"{instruction}: expected a complete BF16 tile and valid lane operands")
        if operation in BINARY and semantics["rounding"] == BINARY[operation]:
            empty, stage = emit_binary(operation, *args)
        elif operation in BROADCAST:
            source, pad = args
            # No padding participates when the input spans a complete tile.
            if type(pad) is not int:
                raise InterfaceError("expected a literal reduction padding word")
            empty, stage = emit(source, operation)
        elif semantics["rounding"] == "table":
            source, = args
            empty, stage = emit(source, operation, table=reference_table(semantics))
        else:
            raise InterfaceError(f"{instruction}: unsupported row operation")
        ops.extend((empty, stage))
        values[name] = stage.results[0]
    return ops
