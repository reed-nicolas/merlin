"""Authored rules for row operations on the exported graph, before loop lowering."""

import torch
from m2m.quantize.authored import AuthoredRule


def _row_input(node):
    x = node.args[0].meta.get("val") if node.args and isinstance(node.args[0], torch.fx.Node) else None
    if (isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype in (torch.float32, torch.bfloat16)
            and x.ndim and all(type(d) is int and d > 0 for d in x.shape)):
        return x


def _softmax(node):
    x = _row_input(node)
    if (x is None or node.kwargs or len(node.args) not in (2, 3)
            or node.args[1] not in (-1, x.ndim - 1)):
        return "softmax requires the last axis of static CPU FP32 or BF16 rows"
    if node.target == torch.ops.aten._softmax.default:
        if len(node.args) != 3 or node.args[2] is not False:
            return "softmax cannot change precision implicitly"
    elif len(node.args) == 3 and node.args[2] not in (None, x.dtype):
        return "softmax cannot change the output dtype"


class _Softmax(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, x, dim, dtype=None):
        return self.operation(x)


def softmax_rules(operation):
    """Keep an authored last-axis softmax intact across re-export."""
    return [AuthoredRule(target, _Softmax(operation), _softmax, "softmax")
            for target in (torch.ops.aten.softmax.int, torch.ops.aten._softmax.default)]
