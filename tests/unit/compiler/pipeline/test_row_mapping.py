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


def example(design=None):
    design = design or load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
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


@pytest.mark.parametrize("mapping", ["rms_norm", "softmax", "softmax_rne"])
@pytest.mark.parametrize("keep", [False, True])
def test_chained_row_and_feature_product(mapping, keep):
    from merlin.compiler.interface.tiles import tile_op

    design, _, _ = example()
    shape = (1, 5, 64)
    x = builtin.TensorType(builtin.f32 if mapping == "softmax_rne" else builtin.bf16, shape)
    w = builtin.TensorType(builtin.bf16, shape[-1:])
    block = Block(arg_types=[x, w])
    row = reduction_op(design, mapping, block.args[0])
    args = [row.results[0], block.args[1]]
    product = tile_op(design, "feature_mul", args[::-1] if keep else args, source=True)
    outputs = [row.results[0], product.results[0]] if keep else [product.results[0]]
    block.add_ops([row, product, func.ReturnOp(*outputs)])
    module = builtin.ModuleOp([func.FuncOp("forward", ([x, w], [v.type for v in outputs]), Region(block))])
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    recipes = [reference_recipe(design, name) for name in (mapping, "feature_mul")]

    def lower(**options):
        plan = {"schema": "merlin.plan", "placement": {"automatic": options}}
        return lower_prepared(prepared, [design], plan, tile_recipe=recipes)

    before = lower()
    assert before.placement["dispatches"] == 2
    result = lower(fusion={"prefer": ["chain"]})
    assert result.placement["dispatches"] == 1
    search = result.dispatch_search
    assert search["selected_edges"] == before.dispatch_search["selected_edges"]
    assert lower(selections={search["program_key"]: search["selected"]}).text == result.text
    form, = forms_of(result.text)
    assert form["mappings"] == [mapping, "feature_mul"]
    from types import SimpleNamespace
    from merlin.oot.repository.hooks import _accepts_dispatch

    raw = SimpleNamespace(accepts=("dispatch_tile",), dispatch_schedules=("chain",), tile_mappings=(mapping,))
    assert not _accepts_dispatch(raw, form)
    raw.tile_mappings += ("feature_mul",)
    assert _accepts_dispatch(raw, form)
    placed = ir.parse(result.text)
    with pytest.raises(InterfaceError):
        verify(placed)
    assert not any(verify(placed, [design])["contractions"].values())
    dispatch, ret = ir.entry_function(placed).body.block.ops
    assert tuple(ret.operands) == tuple(dispatch.results) and len(dispatch.results) == len(outputs)
    row, product, end = dispatch.regions[0].block.ops
    assert product.operands[int(keep)] is row.results[0]
    if keep:
        end.operands = tuple(reversed(end.operands))
        with pytest.raises(InterfaceError):
            verify(placed, [design])
    else:
        row.attributes["axis"] = builtin.StringAttr("0")
        with pytest.raises(InterfaceError):
            verify(placed, [design])
    recipes[0] = dict(recipes[0], precision_authorization="raw_virtual_tile")
    with pytest.raises(InterfaceError):
        lower()


def test_lower_checks_bound_tables_against_golden(tmp_path, monkeypatch):
    import hashlib
    import numpy as np
    from merlin.compiler.frontend.bundle import Argument, Bundle, Program, Result, TensorRef
    from merlin.compiler.pipeline import lower
    from merlin.verification import numerical, reference

    design, _, _ = example()
    tables = {name: bytes(2 * 65536) for name in design.reduction_policy("rms_norm")["tables"]}
    design.reduction_policy("rms_norm")["tables"] = {k: hashlib.sha256(v).hexdigest() for k, v in tables.items()}
    _, module, recipe = example(design)
    text = ir.print_generic(module).encode()
    (tmp_path / "model.mlir").write_bytes(text)
    tensor = TensorRef("bf16", (2, 64), "example", "x")
    record = {"files": {"model.mlir": {"sha256": hashlib.sha256(text).hexdigest()}},
              "census": {"integer_contractions": 0}}
    program = Program("forward", tmp_path, "forward", (Argument(0, "x", "input", tensor),), (Result(0, tensor),), record)
    bundle = Bundle(tmp_path, {"format": "as_authored"}, (program,))
    data = np.ones((2, 64), dtype=reference.storage_dtype("bf16"))
    golden = numerical.ProgramData([data], [np.zeros_like(data)], None, None)
    monkeypatch.setattr(numerical, "load_program", lambda *args, **kwargs: golden)
    result, = lower(bundle, [design], tile_recipe=recipe, numerical_tables=tables)
    assert result.record["check"]["final"]["cpu_golden_bit_exact"] == [True]
    with pytest.raises(reference.ReferenceError, match="table"):
        lower(bundle, [design], tile_recipe=recipe, numerical_tables={})


def test_broadcast_chain_preserves_truncation_and_live_product():
    import ml_dtypes
    import numpy as np
    from merlin.compiler.interface.tiles import tile_op
    from merlin.contracts.numerics.tile_functions import evaluate

    design, _, _ = example()
    dense = builtin.TensorType(builtin.bf16, (1, 3, 8))
    feature = builtin.TensorType(builtin.bf16, (1, 1, 8))
    block = Block(arg_types=[dense, feature, feature])
    x, scale, bias = block.args
    product = tile_op(design, "broadcast_mul", [scale, x], source=True)
    offset = tile_op(design, "broadcast_add", [product.results[0], bias], source=True)
    block.add_ops([product, offset, func.ReturnOp(product.results[0], offset.results[0])])
    module = builtin.ModuleOp([func.FuncOp("forward", ([dense, feature, feature], [dense, dense]), Region(block))])
    prepared = FrontendProgram.from_prepared_ir("forward", ir.print_generic(module))
    recipes = [reference_recipe(design, name) for name in ("broadcast_mul", "broadcast_add")]
    plan = {"schema": "merlin.plan", "placement": {"automatic": {"fusion": {"prefer": ["chain"]}}}}
    selected = lower_prepared(prepared, [design], plan, tile_recipe=recipes)
    assert selected.placement["dispatches"] == 1
    dispatch, ret = ir.entry_function(ir.parse(selected.text)).body.block.ops
    assert len(dispatch.results) == 2 and tuple(ret.operands) == tuple(dispatch.results)
    with pytest.raises(ValueError, match="feature"):
        tile_op(design, "broadcast_mul", [x, x])
    values = np.ones((1, 3, 8), dtype=ml_dtypes.bfloat16)
    side = values[:, :1]
    result, = evaluate(design, "broadcast_mul", [side, values], None)
    shifted, = evaluate(design, "broadcast_add", [result, np.full_like(side, 3 / 512)], None)
    assert np.array_equal(shifted, values)
