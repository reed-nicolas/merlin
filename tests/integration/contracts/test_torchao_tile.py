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
    assert packed[0, :4].view(torch.uint8).tolist() == [0, 128, 8, 126]
    lhs[0, 0] = float("inf")
    with pytest.raises(RuntimeError, match="requires finite inputs"):
        adapter.encode(lhs, lhs)


@pytest.mark.parametrize("high, maximum", [(14, 240), (15, 448)])
def test_finite_operand_witness_follows_the_declared_domain(tmp_path, high, maximum):
    pytest.importorskip("torchao")
    pytest.importorskip("m2m")
    from merlin.compiler.discovery.finite_dot import finite_dot_candidates
    from merlin.compiler.frontend import ir
    from merlin.testgen.quantization.floating import capture

    design = load_design(ATLAS)
    domain = [1, high]
    design.numerics["policy"]["internal_arithmetic"]["operand_domain"]["exponent_range"] = domain
    capture(design, "mxu0_matmul", tmp_path)
    module = ir.parse((tmp_path / "program.mlir").read_text())
    candidate, = finite_dot_candidates(design, module)
    left, right = candidate["operand_proofs"]
    for witness in (left, right):
        assert witness["exponent_range"] == domain
        assert witness["max_units"] == maximum << 149
