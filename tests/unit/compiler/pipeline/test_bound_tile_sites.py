"""Bound source tiles are placement sites whose menu holds only routes with the declared arithmetic."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.materialize import stamp
from merlin.compiler.interface.tiles import (SOURCE, TILE, arithmetic_identity, materialize_tiles, signature, tile_op,
                                             tile_program)
from merlin.compiler.placement import PlacementError, place
from merlin.contracts import load_design

DESIGNS = Path(__file__).resolve().parents[4] / "examples/designs"
NAMES = ("atlas", "gemmini", "mx_gemmini")


def _design(name):
    return load_design(DESIGNS / name / "spec")


def _renamed(design, name, changed=None):
    """The same declared unit under another name; ``changed`` names a mapping whose reduction policy differs."""
    views = {key: {**getattr(design, key), "target": name} if "target" in getattr(design, key) else getattr(design, key)
             for key in ("software", "numerics", "isa", "application")}
    if changed is not None:
        reduction = design.software["mappings"][changed]["reduction"]
        reductions = views["numerics"]["reductions"]
        policy = {**design.reduction_policy(changed), "rounding": "changed"}
        reductions = {**reductions, reduction: {**reductions[reduction], "policy": policy}}
        views["numerics"] = {**views["numerics"], "reductions": reductions}
    if design.configuration is not None:
        views["configuration"] = {**design.configuration, "target": name}
    return replace(design, **views)


def _source(design, mapping):
    if design.is_map(mapping) and design.map_arithmetic(mapping)["policy"]["model"]["engine"] == "static_fp8_quantize":
        inputs, outputs = signature(design, mapping)
        block = Block(arg_types=inputs)
        op = tile_op(design, mapping, block.args,
                     configuration=builtin.DictionaryAttr({"scale_code": builtin.IntegerAttr(120, 64)}))
        block.add_ops((op, func.ReturnOp(*op.results)))
        module = builtin.ModuleOp([func.FuncOp("forward", (inputs, outputs), Region(block))])
        stamp(module, "forward", {design.name: design.sha256})
        program = ir.print_generic(module)
    else:
        program = tile_program(design, mapping)
    text = program.replace(TILE, SOURCE)
    op = next(op for op in ir.parse(text).walk() if ir.op_name(op) == SOURCE)
    return text, {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}


def _routes(site):
    return [(a["unit"], a["mapping"]) for a in site.alternatives]


def _materialize(text, designs, recipe, placement):
    module = ir.parse(text)
    bound = materialize_tiles(module, designs, recipe, routes=placement.tile_routes())
    stamp(module, "forward", placement.units)
    verify(module, designs)
    return module, bound


@pytest.mark.parametrize("name", NAMES)
def test_a_bound_tile_keeps_its_declared_route_by_default(name):
    design = _design(name)
    mappings = list(design.software["mappings"])
    identities = {m: arithmetic_identity(design, m) for m in mappings}
    assert all((identity is None) == design.is_map(m) for m, identity in identities.items())
    assert len({i for i in identities.values() if i is not None}) == len([m for m in mappings if not design.is_map(m)])
    for mapping in mappings:
        text, recipe = _source(design, mapping)
        placement = place(text, [design])
        site, = placement.tiles
        assert _routes(site) == [(design.name, mapping)]
        assert (site.kind, site.unit, site.variant, placement.tile_routes()) == ("bound", design.name, 0, None)
        assert placement.record()["bound_tile_sites"][0]["placed"] == design.name
        assert placement.record()["sites_by_placement"] == {}
        _, bound = _materialize(text, [design], recipe, placement)
        assert "route" not in bound[0]


def test_tiles_of_different_designs_never_substitute():
    designs = [_design(name) for name in NAMES]
    for design in designs:
        for mapping in design.software["mappings"]:
            site, = place(_source(design, mapping)[0], designs).tiles
            assert _routes(site) == [(design.name, mapping)]


def _words(value, rng):
    element = str(value.type.element_type)
    if element.startswith("i"):
        return rng.integers(-3, 4, value.type.get_shape(), dtype=np.int8 if element == "i8" else np.int32)
    from merlin.verification import reference

    codes = rng.choice(np.array([0x00, 0x38, 0xB8, 0x40, 0xC0], dtype=np.uint8), value.type.get_shape())
    return codes.view(reference.storage_dtype(element))


@pytest.mark.parametrize("name", ("atlas", "gemmini"))
def test_a_plan_can_move_a_bound_tile_to_a_unit_with_the_same_arithmetic(name):
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design = _design(name)
    mapping = next(iter(design.software["mappings"]))
    other = _renamed(design, f"{name}_b")
    text, recipe = _source(design, mapping)
    placement = place(text, [design, other], {"sites": {"op0": {"unit": other.name, "variant": 0}}})
    site, = placement.tiles
    assert _routes(site) == [(design.name, mapping), (other.name, mapping)]
    assert placement.tile_routes() == [(other.name, mapping)]
    module, bound = _materialize(text, [design, other], recipe, placement)
    tile = next(op for op in module.walk() if ir.op_name(op) == TILE)
    assert (tile.attributes["unit"].data, tile.attributes["design_sha256"].data) == (other.name, other.sha256)
    assert bound[0]["unit"] == design.name and bound[0]["route"] == {"unit": other.name, "mapping": mapping}

    # The independent reference evaluates the moved tile with the route's own contract: same words.
    source = next(op for op in ir.parse(text).walk() if ir.op_name(op) == SOURCE)
    rng = np.random.default_rng(0)
    inputs = [_words(value, rng) for value in source.operands]
    evaluate = evaluator([design, other])
    before, = reference.evaluate(reference.parse(text), inputs, evaluate_bound=evaluate)
    after, = reference.evaluate(reference.parse(ir.print_generic(module)), inputs, evaluate_bound=evaluate)
    assert exact_words(before, after) and np.any(before.view(np.uint8))


@pytest.mark.parametrize("name", NAMES)
def test_routes_with_other_arithmetic_or_the_host_are_refused(name):
    design = _design(name)
    mapping, *others = design.software["mappings"]
    changed = _renamed(design, f"{name}_c", changed=mapping)
    text, recipe = _source(design, mapping)
    assert arithmetic_identity(changed, mapping) != arithmetic_identity(design, mapping)
    site, = place(text, [design, changed]).tiles
    assert [a["unit"] for a in site.alternatives] == [design.name]
    with pytest.raises(PlacementError, match="not a route with its bound arithmetic"):
        place(text, [design, changed], {"sites": {"op0": {"unit": changed.name, "variant": 0}}})
    with pytest.raises(PlacementError, match="no qualified host implementation"):
        place(text, [design], {"sites": {"op0": "host"}})
    with pytest.raises(PlacementError, match="automatic placement keeps bound tiles"):
        place(text, [design], {"sites": {"op0": {"unit": design.name, "variant": 0}}, "automatic": {}})
    # A unit outside the plan's preference list is not a route.
    same = _renamed(design, f"{name}_b")
    with pytest.raises(PlacementError, match="not a route"):
        place(text, [design, same], {"units": [design.name], "sites": {"op0": {"unit": same.name, "variant": 0}}})
    # Materialization rechecks a forged route, independent of placement.
    with pytest.raises(InterfaceError, match="does not compute the bound arithmetic"):
        materialize_tiles(ir.parse(text), [design, changed], recipe, routes=[(changed.name, mapping)])
    for other in others:
        with pytest.raises(InterfaceError, match="does not compute the bound arithmetic"):
            materialize_tiles(ir.parse(text), [design], recipe, routes=[(design.name, other)])
    with pytest.raises(InterfaceError, match="routes differ"):
        materialize_tiles(ir.parse(text), [design], recipe, routes=[])


@pytest.mark.parametrize("name", NAMES)
def test_the_menu_holds_only_routes_the_selected_compiler_and_allowed_units_offer(name):
    design = _design(name)
    mapping = next(iter(design.software["mappings"]))
    same = _renamed(design, f"{name}_b")
    text, _ = _source(design, mapping)
    assert [a["unit"] for a in place(text, [design, same]).tiles[0].alternatives] == [design.name, same.name]
    # A same-arithmetic route whose mapping the selected compiler does not offer is not on the menu.
    site, = place(text, [design, same], tile_mappings=frozenset()).tiles
    assert _routes(site) == [(design.name, mapping)]
    with pytest.raises(PlacementError, match="not a route"):
        place(text, [design, same], {"sites": {"op0": {"unit": same.name, "variant": 0}}}, tile_mappings=frozenset())
    # A unit that is not among the allowed tile designs is not on the menu either.
    site, = place(text, [design, same], tile_designs=[design]).tiles
    assert [a["unit"] for a in site.alternatives] == [design.name]
    site, = place(text, [design, same], tile_mappings=frozenset({mapping})).tiles
    assert [a["unit"] for a in site.alternatives] == [design.name, same.name]


def _aliased(name="gemmini"):
    """A design whose only mapping has a same-arithmetic alias that a compiler may not offer."""
    design = _design(name)
    mapping = next(iter(design.software["mappings"]))
    mappings = {**design.software["mappings"], f"{mapping}_alias": design.software["mappings"][mapping]}
    aliased = replace(design, software={**design.software, "mappings": mappings})
    aliased.validate()
    return aliased, mapping


def _grade(monkeypatch, tmp_path, sites):
    """Lower one source tile through OOT grading for a compiler whose manifest offers only the declared mapping."""
    from types import SimpleNamespace

    from merlin.oot.grading import input as grading
    from merlin.oot.repository.manifest import IFACE

    design, mapping = _aliased()
    text, recipe = _source(design, mapping)
    manifest = SimpleNamespace(input=IFACE, target=design.name, tile_mappings=(mapping,))
    monkeypatch.setattr("merlin.contracts.load_design", lambda _path: design)
    monkeypatch.setattr(grading.hooks, "load", lambda _repo, _manifest: SimpleNamespace(
        problems=[], plan={"schema": "merlin.plan", "placement": {"sites": sites}}, schemes=None))
    monkeypatch.setattr(grading.hooks, "recipe_of", lambda _path: {"recipe": recipe})
    monkeypatch.setattr(grading.hooks, "admit_recipe", lambda _schemes, _recipe: [])
    monkeypatch.setattr(grading.hooks, "refused_dispatches", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(grading.hooks, "context", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(grading, "check_compile_record", lambda *_args, **_kwargs: None)
    compiled = []
    program = SimpleNamespace(name="forward", text=text, captured=None, interface=False, family="tile", design=None,
                              bundle=SimpleNamespace(path=tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    error = grading.compile_case(lambda *args: compiled.append(args), "compile", tmp_path,
                                 SimpleNamespace(manifest=manifest), program, tmp_path / "input.mlir", out, 1, None)
    return error, compiled, out, mapping


def test_grading_offers_only_the_mappings_its_compiler_manifest_lists(monkeypatch, tmp_path):
    error, compiled, out, mapping = _grade(monkeypatch, tmp_path, {})
    assert error is None and len(compiled) == 1
    site, = json.loads((out / "input.placement.json").read_text())["bound_tile_sites"]
    assert [(a["unit"], a["mapping"]) for a in site["alternatives"]] == [("gemmini", mapping)]


def test_grading_refuses_a_route_its_compiler_manifest_omits(monkeypatch, tmp_path):
    error, compiled, _, _ = _grade(monkeypatch, tmp_path, {"op0": {"unit": "gemmini", "variant": 1}})
    assert "not a route with its bound arithmetic" in error and not compiled


def _bundle(path, design, mapping):
    """A one-program as-authored bundle whose program is one bound source tile, with its reference golden."""
    from merlin.infra.artifacts import file_sha256
    from merlin.verification import reference
    from merlin.verification.tile import evaluator

    text, recipe = _source(design, mapping)
    source = next(op for op in ir.parse(text).walk() if ir.op_name(op) == SOURCE)
    inputs = [_words(value, np.random.default_rng(0)) for value in source.operands]
    golden, = reference.evaluate(reference.parse(text), inputs, evaluate_bound=evaluator([design]))
    program = path / "forward"
    program.mkdir(parents=True)
    (program / "model.mlir").write_text(text)
    np.savez(program / "inputs.npz", a=inputs[0], b=inputs[1])
    np.savez(program / "golden.npz", out=golden)

    def tensor(value):
        return {"dtype": str(value.type.element_type), "shape": list(value.type.get_shape())}

    arguments = [{"index": i, "name": name, "kind": "input", **tensor(value), "source": "inputs.npz", "key": name}
                 for i, (name, value) in enumerate(zip("ab", source.operands, strict=True))]
    results = [{**tensor(source.results[0]), "golden": "golden.npz", "key": "out"}]
    files = {name: {"sha256": file_sha256(program / name)} for name in ("model.mlir", "inputs.npz", "golden.npz")}
    (path / "bundle.json").write_text(json.dumps({
        "schema": "m2m.bundle", "format": "as_authored", "workload": {"name": "tile"},
        "programs": [{"name": "forward", "dir": "forward", "entry": "forward", "arguments": arguments,
                      "results": results, "files": files, "census": {"integer_contractions": 0}}]}))
    return recipe, golden


def test_lower_moves_a_bound_tile_and_the_final_check_is_bit_exact(tmp_path, monkeypatch):
    from merlin.compiler.interface.tiles import contract_digest
    from merlin.compiler.pipeline import lower
    from merlin.compiler.placement import Placement

    design, mapping = _aliased()
    other = _renamed(design, "gemmini_b")
    recipe, golden = _bundle(tmp_path / "bundle", design, mapping)
    assert np.any(golden)
    move = {"schema": "merlin.plan", "placement": {"sites": {"op0": {"unit": other.name, "variant": 0}}}}
    lowered, = lower(tmp_path / "bundle", [design, other], move, tile_recipe=recipe, tile_mappings=(mapping,))
    assert lowered.placement["bound_tiles"][0]["route"] == {"unit": other.name, "mapping": mapping}
    tile, = (op for op in ir.parse(lowered.text).walk() if ir.op_name(op) == TILE)
    assert {key: tile.attributes[key].data for key in ("unit", "mapping", "contract_sha256")} == {
        "unit": other.name, "mapping": mapping, "contract_sha256": contract_digest(other, mapping)}
    final = lowered.record["check"]["final"]
    assert final["ok"] and final["outputs_bit_exact"] == [True] and final["cpu_golden_bit_exact"] == [True]

    # A route the selected compiler does not offer is refused, even with the same arithmetic.
    alias = {"schema": "merlin.plan", "placement": {"sites": {"op0": {"unit": design.name, "variant": 1}}}}
    assert lower(tmp_path / "bundle", [design], alias, tile_recipe=recipe)[0].placement["bound_tiles"][0]["route"]
    with pytest.raises(PlacementError, match="not a route with its bound arithmetic"):
        lower(tmp_path / "bundle", [design], alias, tile_recipe=recipe, tile_mappings=(mapping,))
    # A forged route that placement never offered is refused when the tile is bound.
    changed = _renamed(design, "gemmini_c", changed=mapping)
    monkeypatch.setattr(Placement, "tile_routes", lambda _self: [(changed.name, mapping)])
    with pytest.raises(InterfaceError, match="does not compute the bound arithmetic"):
        lower(tmp_path / "bundle", [design, changed], None, tile_recipe=recipe, tile_mappings=(mapping,))
