"""Authored row recognition on exported FX, before decomposition."""

import pytest
import torch
from m2m.quantize.authored import AuthoredQuantizer, rewrite

from merlin.compiler.quantization.rows import softmax_rules


def _capture(model, x):
    quantizer = AuthoredQuantizer(softmax_rules(torch.neg))
    graph, sites = rewrite(torch.export.export(model, (x,)), quantizer)
    assert any(site["status"] == "replaced" for site in sites)
    return torch.export.export(graph, (x,))


def test_softmax_is_one_authored_call_before_decomposition(tmp_path):
    x = (torch.arange(65).float() / 16 - 2)[None, :]
    ep = _capture(torch.nn.Softmax(dim=-1), x)
    path = tmp_path / "softmax.pt2"
    torch.export.save(ep, path)
    restored = torch.export.load(path)
    call, = (n for n in restored.graph.nodes if n.op == "call_function")
    assert call.target == torch.ops.aten.neg.default
    assert torch.equal(restored.module()(x), -x)
    with pytest.raises(ValueError, match="last axis"):
        _capture(torch.nn.Softmax(dim=0), x)


def test_internal_softmax_uses_the_same_rule():
    class Softmax(torch.nn.Module):
        def forward(self, x):
            return torch.ops.aten._softmax.default(x, -1, False)

    x = torch.randn(2, 4, dtype=torch.bfloat16)
    assert torch.equal(_capture(Softmax(), x).module()(x), -x)
