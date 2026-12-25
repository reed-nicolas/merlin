"""An evaluator answers with the design that it was bound to, also after an edit of that design."""

from pathlib import Path

import numpy as np

from merlin.compiler.frontend import ir
from merlin.compiler.interface.tiles import SOURCE, TILE, tile_program
from merlin.contracts import load_design
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.verification import reference
from merlin.verification.tile import evaluator, exact_words
from tests.assertions import raises


def test_an_edit_of_the_design_reaches_no_bound_evaluator():
    design = load_design(Path(__file__).resolve().parents[3] / "examples/designs/gemmini/spec")
    mapping, (m, n, k) = next((name, signature.mnk) for name, signature in virtual_tile_signatures(design).items()
                              if signature.element == "i8" and signature.mnk[1] == signature.mnk[2])
    module = ir.parse(tile_program(design, mapping).replace(TILE, SOURCE))
    weight = np.zeros((n, k), np.int8)
    weight[0, 1] = 3
    inputs = [np.eye(m, k, dtype=np.int8), weight]
    bound = evaluator([design])
    before, = reference.evaluate(module, inputs, evaluate_bound=bound)
    assert before.any()
    row = design.software["mappings"][mapping]
    row["transpose_weights"] = not row["transpose_weights"]
    after, = reference.evaluate(module, inputs, evaluate_bound=bound)
    assert exact_words(after, before)
    with raises(reference.ReferenceError, contains="a different selected design"):
        reference.evaluate(module, inputs, evaluate_bound=evaluator([design]))
