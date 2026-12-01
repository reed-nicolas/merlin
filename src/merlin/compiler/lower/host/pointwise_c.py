"""Lower checked dense pointwise bodies to the Merlin C region ABI."""

import math
import re


def emit_bf16_relu(name, op):
    """Emit the dense BF16 ordered compare and select body for a ReLU."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError("invalid host region name")
    if (op.name != "linalg.generic" or len(op.inputs) != 1 or len(op.outputs) != 1
            or len(op.results) != 1 or op.inputs[0].type != op.results[0].type
            or op.outputs[0].type != op.results[0].type or op.outputs[0].owner.name != "tensor.empty"):
        raise ValueError("host ReLU requires one dense input and destination")
    typ = op.results[0].type
    shape = typ.get_shape()
    rank = len(shape)
    if str(typ.element_type) != "bf16" or any(dim <= 0 for dim in shape):
        raise ValueError("host ReLU requires static BF16 buffers")
    from xdsl.ir.affine import AffineMap

    if ([item.data for item in op.indexing_maps] != [AffineMap.identity(rank)] * 2
            or [item.data.value for item in op.iterator_types] != ["parallel"] * rank):
        raise ValueError("host ReLU needs identity indexing and parallel iteration")
    body = op.body.block
    if [item.name for item in body.ops] != ["arith.constant", "arith.cmpf", "arith.select", "linalg.yield"]:
        raise ValueError("unsupported host ReLU arithmetic")
    zero, test, select, end = body.ops
    x = body.args[0]
    if (float(zero.value.value.data) != 0 or math.copysign(1, zero.value.value.data) < 0
            or test.predicate.value.data != 4 or tuple(test.operands) != (x, zero.result)
            or tuple(select.operands) != (test.result, zero.result, x)
            or tuple(end.operands) != (select.result,)):
        raise ValueError("host ReLU data flow differs from BF16 ordered less-than zero")
    return f"""
int {name}(void *context, const void *const *inputs, void *const *outputs) {{
  (void)context;
  const uint16_t *input = inputs[0];
  uint16_t *output = outputs[0];
  for (size_t i = 0; i < {math.prod(shape)}u; ++i) {{
    const uint16_t magnitude = input[i] & 0x7fffu;
    output[i] = (input[i] & 0x8000u) && magnitude && magnitude <= 0x7f80u ? 0u : input[i];
  }}
  return 0;
}}
"""
