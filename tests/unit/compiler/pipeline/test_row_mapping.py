from pathlib import Path

import pytest
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.tiles import reference_recipe, reduction_op, source_tiles
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import PlacementError
from merlin.contracts import load_design
from merlin.oot.repository.forms import forms_of


def example():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    typ = builtin.TensorType(builtin.bf16, (2, 64))
    block = Block(arg_types=[typ])
    op = reduction_op(design, "rms_norm", block.args[0])
    block.add_ops((op, func.ReturnOp(op.results[0])))
    module = builtin.ModuleOp([func.FuncOp("forward", ([typ], [typ]), Region(block))])
    return design, module, reference_recipe(design, "rms_norm")


def test_bound_row_uses_only_its_verified_route():
    design, module, recipe = example()
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    site, = lowered.placement["sites"]
    assert [r["unit"] for r in site["alternatives"]] == [design.name]
    assert site["placed"] == design.name
    assert "merlin_iface.reduction" in lowered.text
    assert forms_of(lowered.text)[0]["mapping"] == "rms_norm"
    assert verify(ir.parse(lowered.text), [design])["dispatches"] == {design.name: 1}
    plan["placement"]["sites"] = {site["site"]: "host"}
    with pytest.raises(PlacementError):
        lower_prepared(prepared, [design], plan, tile_recipe=recipe)


def test_row_refusals():
    design, module, recipe = example()
    text = ir.print_generic(module)
    for wrong in (text.replace("2x64", "2x2049"), text.replace("bf16", "f32"),
                  text.replace(recipe["contract_sha256"], "0" * 64), text.replace('axis = "-1"', 'axis = "0"')):
        with pytest.raises(InterfaceError):
            list(source_tiles(ir.parse(wrong), [design], recipe))
    for binding, mappings in ((None, None), (recipe, ["mxu1_matmul"])):
        with pytest.raises(InterfaceError):
            list(source_tiles(module, [design], binding, mappings))
    design.software["mappings"]["rms_norm"]["max_width"] = True
    with pytest.raises(ValueError):
        design.validate()


def test_staged_reference_and_refusals():
    import numpy as np
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design, module, recipe = example()
    x = np.ones((2, 64), dtype=reference.storage_dtype("bf16"))
    with pytest.raises(reference.ReferenceError, match="table"):
        reference.evaluate(module, [x], evaluate_bound=evaluator([design]))

    row = design.software["mappings"]["rms_norm"]
    policy = design.reduction_policy("rms_norm")
    policy["sequence"] = [["sum", "row_sum", ["x", 0]], ["y", "add", ["x", "sum"]]]
    policy["tables"] = {}
    row["stages"] = [row["stages"][1], row["stages"][3]]
    design.validate()
    typ = builtin.TensorType(builtin.bf16, (2, 65))
    block = Block(arg_types=[typ])
    op = reduction_op(design, "rms_norm", block.args[0])
    block.add_ops((op, func.ReturnOp(op.results[0])))
    module = builtin.ModuleOp([func.FuncOp("forward", ([typ], [typ]), Region(block))])
    program = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    recipe = reference_recipe(design, "rms_norm")
    placed = lower_prepared(program, [design], tile_recipe=recipe)
    data = np.ones((2, 65), dtype=x.dtype)
    data[0, -1] = 0.375
    expected = np.full_like(data, 66)
    expected[0] = 65.5
    expected[0, -1] = 64.5
    for form in (module, ir.parse(placed.text)):
        result, = reference.evaluate(form, [data], evaluate_bound=evaluator([design]))
        assert exact_words(result, expected)
    data[0, 0] = np.inf
    with pytest.raises(reference.ReferenceError, match="nonfinite"):
        reference.evaluate(module, [data], evaluate_bound=evaluator([design]))
    op.attributes["contract_sha256"] = builtin.StringAttr("0" * 64)
    with pytest.raises(reference.ReferenceError, match="mapping"):
        reference.evaluate(module, [data], evaluate_bound=evaluator([design]))


def test_row_requires_ordered_reduction_and_implemented_stages():
    from merlin.oot.repository.scheme_contracts import contract_digest, design_schemes

    design, _, recipe = example()
    assert contract_digest(recipe) in design_schemes(design)["contracts"]
    policy = design.reduction_policy("rms_norm")
    last = policy["sequence"][-1]
    last[2] = ["x", "x"]
    with pytest.raises(ValueError):
        design.validate()
    last[2] = ["x", "r"]
    design.software["mappings"]["rms_norm"]["stages"][0]["instruction"] = "missing"
    with pytest.raises(ValueError):
        design.validate()
