"""Bound source tiles are placement sites whose menu holds only routes with the declared arithmetic."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError, verify
from merlin.compiler.interface.materialize import stamp
from merlin.compiler.interface.tiles import SOURCE, TILE, arithmetic_identity, materialize_tiles, tile_program
from merlin.compiler.placement import PlacementError, place
from merlin.contracts import load_design

SPEC = Path(__file__).resolve().parents[4] / "examples/designs/atlas/spec"


def _renamed(design, name, **policy):
    """The same declared unit under another name, optionally with a changed reduction policy."""
    views = {key: {**getattr(design, key), "target": name} if "target" in getattr(design, key) else getattr(design, key)
             for key in ("software", "numerics", "isa", "application")}
    if policy:
        views["numerics"]["policy"] = {**design.numerics["policy"], **policy}
    if design.configuration is not None:
        views["configuration"] = {**design.configuration, "target": name}
    return replace(design, **views)


def _source(design, mapping, seeded=False):
    text = tile_program(design, mapping, seeded=seeded).replace(TILE, SOURCE)
    op = next(op for op in ir.parse(text).walk() if ir.op_name(op) == SOURCE)
    return text, {key: op.attributes[key].data for key in ("mapping", "contract_sha256", "design_sha256")}


def _materialize(text, designs, recipe, placement):
    module = ir.parse(text)
    bound = materialize_tiles(module, designs, recipe, routes=placement.tile_routes())
    stamp(module, "forward", placement.units)
    verify(module, designs)
    return module, bound


def test_a_bound_tile_keeps_its_declared_route_by_default():
    design = load_design(SPEC)
    for mapping, seeded in (("mxu0_matmul", False), ("mxu1_matmul", True)):
        text, recipe = _source(design, mapping, seeded)
        placement = place(text, [design])
        site, = placement.tiles
        # The two MXUs declare different arithmetic, so neither substitutes for the other.
        assert [(a["unit"], a["mapping"]) for a in site.alternatives] == [("atlas", mapping)]
        assert (site.kind, site.unit, site.variant, placement.tile_routes()) == ("bound", "atlas", 0, None)
        assert placement.record()["bound_tile_sites"][0]["placed"] == "atlas"
        assert placement.record()["sites_by_placement"] == {}
        module, bound = _materialize(text, [design], recipe, placement)
        assert "route" not in bound[0]
    assert arithmetic_identity(design, "mxu0_matmul") != arithmetic_identity(design, "mxu1_matmul")


def test_a_plan_can_move_a_bound_tile_to_a_unit_with_the_same_arithmetic():
    from merlin.verification import reference
    from merlin.verification.tile import evaluator, exact_words

    design = load_design(SPEC)
    other = _renamed(design, "atlas_b")
    text, recipe = _source(design, "mxu0_matmul")
    placement = place(text, [design, other], {"sites": {"op0": {"unit": "atlas_b", "variant": 0}}})
    site, = placement.tiles
    assert [(a["unit"], a["mapping"]) for a in site.alternatives] == [("atlas", "mxu0_matmul"), ("atlas_b", "mxu0_matmul")]
    assert placement.tile_routes() == [("atlas_b", "mxu0_matmul")]
    module, bound = _materialize(text, [design, other], recipe, placement)
    tile = next(op for op in module.walk() if ir.op_name(op) == TILE)
    assert (tile.attributes["unit"].data, tile.attributes["design_sha256"].data) == ("atlas_b", other.sha256)
    assert bound[0]["unit"] == "atlas" and bound[0]["route"] == {"unit": "atlas_b", "mapping": "mxu0_matmul"}

    # The independent reference evaluates the moved tile with the route's own contract: same words.
    inputs = [np.zeros((32, 32), dtype=reference.storage_dtype("f8E4M3FN")) for _ in range(2)]
    inputs[0][0, :3], inputs[1][:3, 0] = (1, 0x38, 0xB8), (0xC0, 0x40, 0x41)
    evaluate = evaluator([design, other])
    before, = reference.evaluate(reference.parse(text), inputs, evaluate_bound=evaluate)
    after, = reference.evaluate(reference.parse(ir.print_generic(module)), inputs, evaluate_bound=evaluate)
    assert exact_words(before, after) and np.any(before.view(np.uint16))


def test_routes_with_other_arithmetic_or_the_host_are_refused():
    design = load_design(SPEC)
    other = _renamed(design, "atlas_c", rounding="rtz")
    text, recipe = _source(design, "mxu0_matmul")
    assert arithmetic_identity(other, "mxu0_matmul") is None or (
        arithmetic_identity(other, "mxu0_matmul") != arithmetic_identity(design, "mxu0_matmul"))
    site, = place(text, [design, other]).tiles
    assert [a["unit"] for a in site.alternatives] == ["atlas"]
    with pytest.raises(PlacementError, match="not a route with its bound arithmetic"):
        place(text, [design, other], {"sites": {"op0": {"unit": "atlas_c", "variant": 0}}})
    with pytest.raises(PlacementError, match="no qualified host implementation"):
        place(text, [design], {"sites": {"op0": "host"}})
    with pytest.raises(PlacementError, match="automatic placement keeps bound tiles"):
        place(text, [design], {"sites": {"op0": {"unit": "atlas", "variant": 0}}, "automatic": {}})
    # A unit outside the plan's preference list is not a route.
    same = _renamed(design, "atlas_b")
    with pytest.raises(PlacementError, match="not a route"):
        place(text, [design, same], {"units": ["atlas"], "sites": {"op0": {"unit": "atlas_b", "variant": 0}}})
    # Materialization rechecks a forged route, independent of placement.
    with pytest.raises(InterfaceError, match="does not compute the bound arithmetic"):
        materialize_tiles(ir.parse(text), [design, other], recipe, routes=[("atlas_c", "mxu0_matmul")])
    with pytest.raises(InterfaceError, match="does not compute the bound arithmetic"):
        materialize_tiles(ir.parse(text), [design], recipe, routes=[("atlas", "mxu1_matmul")])
    with pytest.raises(InterfaceError, match="routes differ"):
        materialize_tiles(ir.parse(text), [design], recipe, routes=[])


def test_the_menu_holds_only_routes_the_selected_compiler_and_allowed_units_offer():
    design = load_design(SPEC)
    same = _renamed(design, "atlas_b")
    text, _ = _source(design, "mxu0_matmul")
    full, = place(text, [design, same]).tiles
    assert [a["unit"] for a in full.alternatives] == ["atlas", "atlas_b"]
    # A same-arithmetic route whose mapping the selected compiler does not offer is not on the menu.
    site, = place(text, [design, same], tile_mappings=frozenset({"mxu1_matmul"})).tiles
    assert [(a["unit"], a["mapping"]) for a in site.alternatives] == [("atlas", "mxu0_matmul")]
    with pytest.raises(PlacementError, match="not a route"):
        place(text, [design, same], {"sites": {"op0": {"unit": "atlas_b", "variant": 0}}},
              tile_mappings=frozenset({"mxu1_matmul"}))
    # A unit that is not among the allowed tile designs is not on the menu either.
    site, = place(text, [design, same], tile_designs=[design]).tiles
    assert [a["unit"] for a in site.alternatives] == ["atlas"]
    site, = place(text, [design, same], tile_mappings=frozenset({"mxu0_matmul"})).tiles
    assert [a["unit"] for a in site.alternatives] == ["atlas", "atlas_b"]
