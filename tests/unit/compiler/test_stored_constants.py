import torch

from merlin.compiler.normalize.constants import fold_stored


def test_stored_branch_with_shared_reader_and_live_sibling():
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.tensor([2.]))

        def forward(self, x):
            a = self.scale * 3
            return a * 4, a * x, x * 5

    program = torch.export.export(Scale(), (torch.tensor([7.]),))
    state, live, product, *_ = program.graph.nodes

    def evaluate(node, values):
        return values[node.args[0]] * node.args[1]

    def fold(mutable):
        return fold_stored(program, {}, mutable, operations={"aten.mul.Tensor"},
                           endpoint=lambda n: n.args[1] == 4, read=lambda n, v: v,
                           evaluate=evaluate, lift=lambda rows, roots: (rows, roots))

    rows, roots = fold(set())
    assert list(roots) == [state] and live not in rows
    assert list(rows)[0] is product and [v.item() for v in rows.values()] == [6., 24.]
    assert not fold({state})
    assert not fold({product})


def test_reference_only_math_still_requires_a_qualified_supplier(tmp_path):
    import pytest
    from merlin.runtime.host_math_supplier.qualification import qualify_supplier

    with pytest.raises(ValueError, match="policy differs"):
        qualify_supplier([], tmp_path, tmp_path / "log", policy_sha256="", vectors_sha256="",
                         reference_functions=["sinf"])
