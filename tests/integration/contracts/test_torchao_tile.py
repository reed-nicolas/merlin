from pathlib import Path

import pytest

from merlin.contracts import load_design


ATLAS = Path(__file__).resolve().parents[3] / "examples/designs/atlas/spec"


def test_atlas_torchao_rule_checks_hardware_domain():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchao")
    pytest.importorskip("m2m.quantize.authored")
    from m2m.quantize.authored import rewrite
    from merlin.compiler.quantization.torchao import FloatingTileQuantization

    class Product(torch.nn.Module):
        def forward(self, lhs, rhs):
            return lhs @ rhs

    adapter = FloatingTileQuantization(load_design(ATLAS), "mxu0_matmul")
    narrow = torch.ones(32, 16), torch.ones(16, 32)
    with pytest.raises(ValueError, match="expected logical CPU FP32 operand"):
        rewrite(torch.export.export(Product(), narrow), adapter.quantizer())

    lhs = torch.zeros(32, 32)
    boundary = adapter.profile["flush_below"]
    lhs[0, :4] = torch.tensor([boundary / 2, -boundary / 2, boundary, 448.0])
    packed, _ = adapter.encode(lhs, lhs)
    assert packed[0, :4].view(torch.uint8).tolist() == [0, 128, 8, 119]
    lhs[0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="requires finite inputs"):
        adapter.encode(lhs, lhs)


def test_atlas_torchao_linear_uses_declared_quantizer_and_scaled_tile():
    torch = pytest.importorskip("torch")
    pytest.importorskip("m2m.quantize.authored")
    from m2m.quantize.authored import rewrite
    from merlin.compiler.quantization.torchao import ScaledLinearQuantization

    with pytest.raises(ValueError, match="scale_code"):
        ScaledLinearQuantization(load_design(ATLAS), "mxu1_matmul")
    adapter = ScaledLinearQuantization(load_design(ATLAS), "mxu1_matmul", exponents=(-2, [0] * 32))
    lhs = torch.ones(32, 32)
    lhs[0, :6] = torch.tensor([2000.0, -float("inf"), float("nan"), -0.0, 2.0 ** -9, 2.0 ** -8 * 1.0625])
    codes, scale, _, exponents = adapter.encode(lhs.bfloat16(), lhs.bfloat16())
    assert codes[0, :6].tolist() == [0x7E, 0xFE, 0, 0, 0, 0x01 << 3] and scale.item() == 125
    assert exponents.flatten().tolist() == [0] * 32

    linear = torch.nn.Linear(32, 32).eval()
    x = torch.randn(32, 32, generator=torch.Generator().manual_seed(3))
    deployed, sites = rewrite(torch.export.export(linear, (x,)), adapter.quantizer())
    assert [site["status"] for site in sites] == ["replaced"]
    expected = adapter(x, linear.weight, linear.bias).view(torch.int16)
    assert torch.equal(torch.export.export(deployed, (x,)).module()(x).view(torch.int16), expected)
