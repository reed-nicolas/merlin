from pathlib import Path

import pytest
from xdsl.dialects.builtin import StringAttr

from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import FrontendProgram
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.tiles import SOURCE, TILE, materialize_tiles, reference_recipe, tile_program
from merlin.compiler.pipeline import lower_prepared
from merlin.compiler.placement import PlacementError
from merlin.contracts import load_design
from merlin.oot.repository.forms import forms_of


def test_only_bound_source_tiles_can_dispatch():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu1_matmul"
    source = tile_program(design, mapping, seeded=True).replace(TILE, SOURCE)
    module = ir.parse(source)
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    with pytest.raises(InterfaceError, match="bound numerical recipe"):
        materialize_tiles(module, [design], {**recipe, "contract_sha256": "0" * 64})
    assert materialize_tiles(module, [design], recipe)[0]["mapping"] == mapping
    assert verify(module, [design]) == {"dispatches": {"atlas": 1}, "contractions": {"atlas": 1}, "host_ops": 0}
    assert forms_of(ir.print_generic(module))[0]["form"] == "dispatch_tile"
    tile = next(op for op in module.walk() if ir.op_name(op) == TILE)
    tile.attributes["mapping"] = StringAttr("mxu0_matmul")
    with pytest.raises(InterfaceError, match="contract digest"):
        verify(module, [design])


def test_seeding_requires_an_instruction_for_loading_the_partial():
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    with pytest.raises(InterfaceError, match="instruction bindings"):
        tile_program(design, "mxu0_matmul", seeded=True)


@pytest.mark.parametrize(("target", "mapping"), [
    ("gemmini", "matmul"), ("atlas", "mxu1_matmul"), ("mx_gemmini", "projection"),
])
def test_bound_tile_is_a_placement_site_with_only_its_verified_route(target, mapping):
    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs" / target / "spec")
    text = tile_program(design, mapping).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", text)
    recipe = reference_recipe(design, mapping)
    plan = {"schema": "merlin.plan", "placement": {"automatic": {}}}
    lowered = lower_prepared(prepared, [design], plan, tile_recipe=recipe)
    site, = lowered.placement["sites"]
    assert (site["kind"], site["placed"], site["why"]) == ("bound_tile", design.name, "bound numerical recipe")
    assert [row["unit"] for row in site["alternatives"]] == [design.name]
    assert lowered.placement["sites_by_placement"] == {design.name: 1}
    assert lowered.placement["dispatches"] == 1
    search = lowered.dispatch_search
    alternative, = search["alternatives"]
    assert alternative["signature"]["contract_sha256"] == recipe["contract_sha256"]
    assert search["selected"] == search["baseline"] == [alternative["id"]]
    plan["placement"]["automatic"]["selections"] = {search["program_key"]: search["selected"]}
    assert lower_prepared(prepared, [design], plan, tile_recipe=recipe).text == lowered.text
    assert search["trial_queue"] == []
    plan["placement"]["sites"] = {site["site"]: "host"}
    with pytest.raises(PlacementError, match="only has its verified route"):
        lower_prepared(prepared, [design], plan, tile_recipe=recipe)


def test_reuse_needs_a_live_ssa_edge_and_an_unobserved_partial():
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import reuse_candidates, tile_op

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module = ir.parse(tile_program(design, "mxu1_matmul"))
    function = ir.entry_function(module)
    block = function.body.block
    first, ret = block.ops
    second = tile_op(design, "mxu1_matmul", [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight", "retain_rounded_partial"]
    source = ir.print_generic(module).replace(TILE, SOURCE)
    prepared = FrontendProgram.from_prepared_ir("forward", source)
    lowered = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"automatic": {}}},
                            tile_recipe=reference_recipe(design, "mxu1_matmul"))
    search = lowered.dispatch_search
    producer, consumer = search["selected"]
    assert search["selected_edges"] == [
        {"operation": 1, "operand": 2, "value": "op:0:0", "producer": producer, "consumer": consumer},
    ]
    # Observing the intermediate output prevents folding its readout away.
    block.erase_op(block.last_op)
    block.add_op(func.ReturnOp(first.results[0], second.results[0]))
    assert [r["kind"] for r in reuse_candidates(function, [design])] == ["retain_weight"]


def test_selected_residency_is_verified_against_the_actual_ssa():
    from xdsl.dialects import func

    from merlin.compiler.interface.tiles import reuse_options, select_reuse, tile_op
    from merlin.compiler.placement import PlacementError

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    mapping = "mxu0_matmul"
    module = ir.parse(tile_program(design, mapping))
    function = ir.entry_function(module)
    block = function.body.block
    first, ret = block.ops
    second = tile_op(design, mapping, block.args)
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    block.add_op(func.ReturnOp(second.results[0]))

    option, = reuse_options(function, [design], "current")
    assert option["id"] != reuse_options(function, [design], "other")[0]["id"]
    with pytest.raises(PlacementError, match="unknown"):
        select_reuse(module, [option], ["0" * 64])
    select_reuse(module, [option], [option["id"]])
    assert verify(module, [design])["dispatches"] == {"atlas": 2}

    second.operands = (block.args[0], block.args[0])
    with pytest.raises(InterfaceError, match="legal residency edge"):
        verify(module, [design])


def test_reference_resolves_bound_source_and_interface_tiles():
    import numpy as np

    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    text = tile_program(design, "mxu0_matmul")
    inputs = [np.zeros((32, 32), dtype=reference.storage_dtype("f8E4M3FN")) for _ in range(2)]
    inputs[0][0, 0], inputs[1][0, 0] = 1, -2
    expected = np.zeros((32, 32), dtype=reference.storage_dtype("bf16"))
    expected[0, 0] = -2
    for source in (text.replace(TILE, SOURCE), text):
        actual, = reference.evaluate(reference.parse(source), inputs, evaluate_bound=evaluator([design]))
        assert exact_words(actual, expected)
        mutated = expected.copy()
        mutated.view(np.uint16)[0, 1] = 0x8000  # Negative zero is a different BF16 word.
        assert not exact_words(actual, mutated)


def test_tile_admission_is_limited_to_verified_values(tmp_path):
    from functools import partial
    from types import SimpleNamespace

    from xdsl.dialects.tensor import EmptyOp

    from merlin.compiler.frontend import FrontendRefusal
    from merlin.compiler.frontend.bundle import Argument, Program, Result, TensorRef
    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.compiler.interface.tiles import verified_tile_values
    from merlin.infra.artifacts import file_sha256

    mapping = "test_tile"
    row = {
        "tile": (2, 2, 2), "transpose_weights": False, "reduction": "sum",
        "operand_storage": "buffer", "result_storage": "buffer",
        "stages": [{"role": role, "instruction": role} for role in ("load_weights", "first_product", "readout")],
    }
    design = SimpleNamespace(
        name="fixture", sha256="1" * 64, isa={"instructions": []},
        software={"mappings": {mapping: row}, "configuration": {}},
        numerics={
            "reductions": {"sum": {
                "operand": "word", "partial_sum": "word", "accumulator": "word", "result": "word",
                "mac": None, "add": None, "readout": None,
            }},
            "formats": {"word": {"kind": "signed_integer", "bits": 16}}, "functions": {},
        },
        memory=lambda _: {}, reduction_policy=lambda _: {}, is_map=lambda _: False,
        matrix_mappings=lambda: {mapping: row},
    )
    module = ir.parse(tile_program(design, mapping).replace(TILE, SOURCE))
    op = next(op for op in module.walk() if ir.op_name(op) == SOURCE)
    recipe = {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}
    verify_tiles = partial(verified_tile_values, designs=[design], recipe=recipe, mappings=[mapping])

    def tensor(value):
        return TensorRef(str(value.type.element_type), value.type.get_shape(), "", "")

    model = tmp_path / "model.mlir"
    arguments = tuple(Argument(i, str(i), "input", tensor(value)) for i, value in enumerate(op.operands))
    results = (Result(0, tensor(op.results[0])),)

    def make_program():
        model.write_text(ir.print_generic(module))
        return Program("forward", tmp_path, "forward", arguments, results, {
            "files": {"model.mlir": {"sha256": file_sha256(model)}}, "census": {"integer_contractions": 0},
        })

    program = make_program()
    assert prepare_program(program, "as_authored", verify_tiles=verify_tiles)
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(program, "as_authored")
    with pytest.raises(InterfaceError, match="unavailable"):
        prepare_program(program, "as_authored", verify_tiles=partial(verify_tiles, mappings=[]))
    op.parent_block().insert_op_before(EmptyOp([], op.results[0].type), op)
    with pytest.raises(FrontendRefusal, match=r"C06 \(received\)"):
        prepare_program(make_program(), "as_authored", verify_tiles=verify_tiles)


def _chained_tiles(design, observe_first=False):
    from xdsl.dialects import func
    from merlin.compiler.interface.tiles import tile_op

    module = ir.parse(tile_program(design, "mxu1_matmul"))
    block = ir.entry_function(module).body.block
    first, ret = block.ops
    second = tile_op(design, "mxu1_matmul", [*block.args, first.results[0]])
    block.insert_op_before(second, ret)
    block.erase_op(ret)
    returned = (first.results[0], second.results[0]) if observe_first else (second.results[0],)
    block.add_op(func.ReturnOp(*returned))
    ir.entry_function(module).function_type = func.FunctionType.from_lists(
        [a.type for a in block.args], [v.type for v in returned])
    return module, first, second


def _outputs(module, design, flip=False):
    import numpy as np

    from merlin.verification import reference
    from merlin.verification.tile import evaluator

    rng = np.random.default_rng(11)
    values = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    inputs = [rng.choice(values, (32, 32)).astype(reference.storage_dtype("f8E4M3FN")) for _ in range(2)]
    if flip:
        codes = inputs[0].view(np.uint8).reshape(-1)
        codes[np.flatnonzero(codes & 0x7F)[0]] ^= 0x80
    text = ir.print_generic(module)
    return [np.asarray(r).view(np.uint16).copy() for r in
            reference.evaluate(reference.parse(text), inputs, evaluate_bound=evaluator([design]))]


@pytest.mark.parametrize("observe_first", [False, True])
def test_connected_tiles_run_as_one_exact_dispatch(observe_first):
    import numpy as np

    from merlin.compiler.interface.materialize import connect

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module, first, second = _chained_tiles(design, observe_first)
    before = _outputs(module, design)
    assert all(words.any() for words in before)
    dispatch = connect(ir.entry_function(module), [first, second], {})
    assert len(dispatch.results) == 1 + observe_first
    assert verify(module, [design]) == {"dispatches": {"atlas": 1}, "contractions": {"atlas": 2}, "host_ops": 0}
    after = _outputs(ir.parse(ir.print_generic(module)), design)
    assert len(after) == len(before) and all(np.array_equal(a, b) for a, b in zip(after, before))
    assert forms_of(ir.print_generic(module)) == [
        {"form": "dispatch_tile", "sites": [], "unit": "atlas", "mappings": ["mxu1_matmul"]}]


def test_connect_runs_groups_only_adjacent_members():
    from merlin.compiler.interface.materialize import connect_runs

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module, first, second = _chained_tiles(design)
    assert connect_runs(ir.entry_function(module), {}) == [{"unit": "atlas", "mappings": ["mxu1_matmul"], "members": 2}]
    assert verify(module, [design])["dispatches"] == {"atlas": 1}
    module, first, second = _chained_tiles(design)
    reader = ir.context().get_op("test.read").create(operands=[first.operands[0]], result_types=[])
    ir.entry_function(module).body.block.insert_op_before(reader, second)
    assert connect_runs(ir.entry_function(module), {}) == []


def test_connect_refuses_a_result_read_inside_the_group():
    from merlin.compiler.interface.materialize import OutlineError, connect

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module, first, second = _chained_tiles(design)
    reader = ir.context().get_op("test.read").create(operands=[first.results[0]], result_types=[])
    ir.entry_function(module).body.block.insert_op_before(reader, second)
    with pytest.raises(OutlineError, match="read before the group's last member"):
        connect(ir.entry_function(module), [first, second], {})
    with pytest.raises(OutlineError, match="two or more"):
        connect(ir.entry_function(module), [first], {})


def test_a_target_plan_connects_adjacent_bound_tiles(tmp_path):
    from functools import partial

    import numpy as np

    from merlin.compiler.frontend.bundle import Argument, Program, Result, TensorRef
    from merlin.compiler.frontend.prepare import prepare_program
    from merlin.compiler.interface.tiles import verified_tile_values
    from merlin.compiler.pipeline import lower_prepared
    from merlin.infra.artifacts import file_sha256

    design = load_design(Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec")
    module, first, second = _chained_tiles(design)
    recipe = {key: first.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}

    def tensor(value):
        return TensorRef(str(value.type.element_type), value.type.get_shape(), "", "")

    block = ir.entry_function(module).body.block
    model = tmp_path / "model.mlir"
    model.write_text(ir.print_generic(module).replace(TILE, SOURCE))
    program = Program("forward", tmp_path, "forward",
                      tuple(Argument(i, str(i), "input", tensor(a)) for i, a in enumerate(block.args)),
                      (Result(0, tensor(second.results[0])),),
                      {"files": {"model.mlir": {"sha256": file_sha256(model)}}, "census": {"integer_contractions": 0}})
    verify_tiles = partial(verified_tile_values, designs=[design], recipe=recipe, mappings=["mxu1_matmul"])
    prepared = prepare_program(program, "as_authored", verify_tiles=verify_tiles)
    separate = lower_prepared(prepared, [design], tile_recipe=recipe)
    assert separate.placement["dispatches"] == 2 and "connected_dispatches" not in separate.placement
    connected = lower_prepared(prepared, [design], {"schema": "merlin.plan", "placement": {"connect": True}},
                               tile_recipe=recipe)
    assert connected.placement["connected_dispatches"] == [{"unit": "atlas", "mappings": ["mxu1_matmul"], "members": 2}]
    assert connected.placement["dispatches"] == 1
    assert verify(ir.parse(connected.text), [design])["dispatches"] == {"atlas": 1}
    expected = _outputs(module, design)
    for lowered in (separate, connected):
        words = _outputs(ir.parse(lowered.text), design)
        assert len(words) == len(expected) and all(np.array_equal(a, b) for a, b in zip(words, expected))
    mutated = _outputs(ir.parse(connected.text), design, flip=True)
    assert not all(np.array_equal(a, b) for a, b in zip(mutated, expected))
