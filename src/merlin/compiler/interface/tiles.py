"""Typed interface for an explicitly bound, target-defined reduction instruction.

The source operation already calls the selected numerical contract. Ordinary
framework matrix products require a separate precision decision before export.
"""
from math import prod

from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.rewriter import Rewriter

from merlin.common.digest import canonical_sha256, is_sha256
from merlin.compiler.frontend import ir
from merlin.compiler.interface import InterfaceError

SOURCE = "m2m_contract.tile"
TILE = "merlin_iface.tile"
SCALED = "merlin_iface.scaled_tile"
QUANTIZE_SOURCE = "m2m_contract.quantize"
MAP_SOURCE = "m2m_contract.map"
SCALED_SOURCE = "m2m_contract.scaled_tile"
SOURCES = {SOURCE: TILE, QUANTIZE_SOURCE: TILE, MAP_SOURCE: TILE, SCALED_SOURCE: SCALED}
PINS = ("unit", "mapping", "design_sha256", "contract_sha256")
REUSE = "merlin_iface.tile_reuse"
REUSE_FIELDS = ("id", "kind", "producer", "consumer", "unit", "mapping")
REUSE_INDICES = ("producer", "consumer")


def contract_digest(design, mapping):
    row = design.software["mappings"][mapping]
    if row.get("operation") == "map":
        arithmetic = design.map_arithmetic(mapping)
        return canonical_sha256({
            "mapping": row, "map": arithmetic,
            "isa": canonical_sha256(design.isa),
            "configuration": design.software["configuration"],
            "memory": {key: design.memory(row[key]) for key in ("operand_storage", "result_storage")},
            "formats": {name: design.numerics["formats"][name]
                        for name in (*arithmetic["inputs"], *arithmetic["results"])},
        })
    reduction = design.numerics["reductions"][row["reduction"]]
    return canonical_sha256({
        "mapping": row, "reduction": reduction, "policy": design.reduction_policy(mapping),
        "isa": canonical_sha256(design.isa),
        "configuration": design.software["configuration"],
        "memory": {key: design.memory(row[key]) for key in ("operand_storage", "result_storage")},
        "formats": {role: design.numerics["formats"][reduction[role]]
                    for role in ("operand", "partial_sum", "accumulator", "result")},
        "functions": {role: design.numerics["functions"][reduction[role]]
                      for role in ("mac", "add", "readout") if reduction[role] is not None},
    })


def _element(fmt):
    if fmt["kind"] == "signed_integer":
        return builtin.IntegerType(fmt["bits"])
    if fmt["kind"] == "unsigned_integer":
        return builtin.IntegerType(fmt["bits"], builtin.Signedness.UNSIGNED)
    formats = {("fp8.e4m3.raw", 8): builtin.Float8E4M3FNType, ("bf16.raw", 16): builtin.BFloat16Type}
    constructor = formats.get((fmt.get("name"), fmt["bits"]))
    if constructor is None:
        raise InterfaceError(f"unsupported tensor element format {fmt}")
    return constructor()


def _types(design, mapping, seeded):
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if signature is not None and signature.lane_precision:
        if seeded:
            raise InterfaceError(f"{mapping} does not support a seeded packed block tile")
        lhs, rhs, result = signature.shapes
        return [builtin.TensorType(builtin.i8, shape) for shape in (lhs, rhs)], builtin.TensorType(builtin.bf16, result)
    row = design.software["mappings"][mapping]
    reduction = design.numerics["reductions"][row["reduction"]]
    roles = {s["role"] for s in row["stages"]}
    if not {"load_weights", "first_product", "readout"} <= roles or seeded and "load_seed" not in roles:
        raise InterfaceError(f"{mapping} lacks the instruction bindings for this tile")
    m, n, k = row["tile"]
    operand, result = (_element(design.numerics["formats"][reduction[role]]) for role in ("operand", "result"))
    inputs = [builtin.TensorType(operand, (m, k)),
              builtin.TensorType(operand, (n, k) if row["transpose_weights"] else (k, n))]
    output = builtin.TensorType(result, (m, n))
    if seeded:
        inputs.append(output)
    return inputs, output


def _map_types(design, mapping):
    """N input tiles and M results, shaped by the map's reference engine."""
    from merlin.verification.tile import map_engine

    formats = design.numerics["formats"]
    arithmetic = design.map_arithmetic(mapping)
    try:
        inputs, results = map_engine(design, mapping).shapes
    except ValueError as error:
        raise InterfaceError(str(error)) from error
    return ([builtin.TensorType(_element(formats[name]), shape) for name, shape in zip(arithmetic["inputs"], inputs, strict=True)],
            [builtin.TensorType(_element(formats[name]), shape) for name, shape in zip(arithmetic["results"], results, strict=True)])


def _verify_map_tile(op, design, mapping, attrs):
    if ir.op_name(op) not in (SOURCE, QUANTIZE_SOURCE, MAP_SOURCE, TILE) or op.regions or op.successors:
        raise InterfaceError("a bound map tile has no regions or successors")
    if attrs != _pins(design, mapping):
        raise InterfaceError("tile mapping, unit or contract digest differs from the selected design")
    from merlin.verification.tile import map_engine

    try:
        map_engine(design, mapping).configured(configuration(op))
    except ValueError as error:
        raise InterfaceError(str(error)) from error
    from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse

    refuse(forbidden(design), instruction_uses(design, mapping), what=f"tile {mapping}")
    inputs, outputs = _map_types(design, mapping)
    if [v.type for v in op.operands] != inputs or [v.type for v in op.results] != outputs:
        raise InterfaceError(f"{mapping} tile expects {inputs} -> {outputs}")


def configuration(op):
    """The per-call values a bound operation carries for what its contract leaves open."""
    value = op.attributes.get("configuration")
    if value is None:
        return {}
    if not isinstance(value, builtin.DictionaryAttr) or not all(
            isinstance(v, (builtin.IntegerAttr, builtin.StringAttr)) for v in value.data.values()):
        raise InterfaceError("a configuration is a dictionary of integers and strings")
    return {k: v.value.data if isinstance(v, builtin.IntegerAttr) else v.data for k, v in value.data.items()}


def _scaled_types(design, mapping, biased):
    """Codes and scale of each operand, an optional bias, and the restored result, from the declared scales."""
    row = design.software["mappings"][mapping]
    scale = design.reduction_policy(mapping).get("scale", {})
    inputs, output = _types(design, mapping, False)
    formats = design.numerics["formats"]
    try:
        scales = [builtin.TensorType(_element(formats[s["format"]]), _block(value.get_shape(), s["elements"]))
                  for s, value in zip((scale["operands"]["lhs"], scale["operands"]["rhs"]), inputs, strict=True)]
    except (KeyError, TypeError, StopIteration) as error:
        raise InterfaceError(f"{mapping} declares no operand scales") from error
    if row.get("operation") != "matmul" or not row["transpose_weights"]:
        raise InterfaceError(f"{mapping} is not a scaled matrix tile")
    bias = [builtin.TensorType(output.element_type, output.get_shape()[1:])] if biased else []
    return [inputs[0], scales[0], inputs[1], scales[1], *bias], output


def _block(shape, elements):
    """The shape of one scale per trailing block of ``elements`` elements."""
    rank = next(r for r in range(1, len(shape) + 1) if prod(shape[len(shape) - r:]) == elements)
    return (*shape[:len(shape) - rank], *(1,) * rank)


def _verify_scaled_tile(op, design):
    attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
    mapping = attrs["mapping"]
    if (ir.op_name(op) not in (SCALED_SOURCE, SCALED) or op.regions or op.successors
            or len(op.operands) not in (4, 5) or len(op.results) != 1 or "configuration" in op.attributes):
        raise InterfaceError("a bound scaled tile has codes and scale of each operand, an optional bias and one result")
    if mapping not in design.matrix_mappings() or attrs != _pins(design, mapping):
        raise InterfaceError("tile mapping, unit or contract digest differs from the selected design")
    from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse

    refuse(forbidden(design), instruction_uses(design, mapping), what=f"tile {mapping}")
    inputs, output = _scaled_types(design, mapping, len(op.operands) == 5)
    if [v.type for v in op.operands] != inputs or [v.type for v in op.results] != [output]:
        raise InterfaceError(f"{mapping} scaled tile expects {inputs} -> {output}")


def _pins(design, mapping):
    return dict(zip(PINS, (design.name, mapping, design.sha256, contract_digest(design, mapping)), strict=True))


def reference_recipe(design, mapping):
    """Identity of a raw tile whose executable semantics the selected spec defines."""
    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    if mapping not in virtual_tile_signatures(design):
        raise InterfaceError(f"{design.name}.{mapping} has no executable virtual tile")
    identity = _pins(design, mapping)
    del identity["unit"]
    return {"schema": "merlin.oot.tile_recipe.v1", **identity, "precision_authorization": "raw_virtual_tile"}


def verify_tile(op, design):
    if ir.op_name(op) in (SCALED_SOURCE, SCALED):
        return _verify_scaled_tile(op, design)
    mapping = getattr(op.attributes.get("mapping"), "data", None)
    if design.is_map(mapping):
        return _verify_map_tile(op, design, mapping, {k: getattr(op.attributes.get(k), "data", None) for k in PINS})
    if (ir.op_name(op) not in (SOURCE, TILE) or op.regions or op.successors or len(op.operands) not in (2, 3)
            or "configuration" in op.attributes):
        raise InterfaceError("a bound tile has two operands, an optional seed and no regions or successors")
    if len(op.results) != 1:
        raise InterfaceError("a bound tile has one result")
    attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
    mapping = attrs["mapping"]
    if mapping not in design.software["mappings"] or design.is_map(mapping) or attrs != _pins(design, mapping):
        raise InterfaceError("tile mapping, unit or contract digest differs from the selected design")
    from merlin.contracts.isa.policy import forbidden, instruction_uses, refuse

    refuse(forbidden(design), instruction_uses(design, mapping), what=f"tile {mapping}")
    inputs, output = _types(design, mapping, len(op.operands) == 3)
    if [v.type for v in op.operands] != inputs or [v.type for v in op.results] != [output]:
        raise InterfaceError(f"{mapping} tile expects {inputs} -> {output}")


def signature(design, mapping, *, scaled=False, operands=2):
    """Operand and result types of a bound operation with ``operands`` operands, as the design declares them."""
    if scaled:
        inputs, output = _scaled_types(design, mapping, operands == 5)
        return inputs, [output]
    if design.is_map(mapping):
        return _map_types(design, mapping)
    inputs, output = _types(design, mapping, operands == 3)
    return inputs, [output]


def tile_op(design, mapping, operands, *, name=TILE, configuration=None):
    outputs = signature(design, mapping, scaled=name == SCALED, operands=len(operands))[1]
    attributes = {key: builtin.StringAttr(value) for key, value in _pins(design, mapping).items()}
    if configuration is not None:
        attributes["configuration"] = configuration
    op = ir.context().get_op(name).create(operands=operands, result_types=outputs, attributes=attributes)
    verify_tile(op, design)
    return op


def tile_program(design, mapping, *, seeded=False):
    from merlin.compiler.interface.materialize import stamp

    if design.is_map(mapping):
        if seeded:
            raise InterfaceError(f"{mapping} is a map tile and takes no seed")
        inputs, outputs = _map_types(design, mapping)
    else:
        inputs, output = _types(design, mapping, seeded)
        outputs = [output]
    block = Block(arg_types=inputs)
    op = tile_op(design, mapping, block.args)
    block.add_ops((op, func.ReturnOp(*op.results)))
    module = builtin.ModuleOp([func.FuncOp("forward", (inputs, outputs), Region(block))])
    stamp(module, "forward", {design.name: design.sha256})
    module.verify()
    return ir.print_generic(module)


def reuse_candidates(function, designs):
    """Dataflow eligibility only. A physical backend still checks resource allocation and timing."""
    units = {d.name: d for d in designs}
    candidates = []
    last_weight, partials = {}, {}
    site = 0
    for op in function.body.block.ops:
        if ir.op_name(op) != TILE or units[op.attributes["unit"].data].is_map(op.attributes["mapping"].data):
            # An unknown host operation or a different dispatch can clobber device state.
            last_weight.clear()
            partials.clear()
            continue
        attrs = op.attributes
        unit, mapping = attrs["unit"].data, attrs["mapping"].data
        row = units[unit].software["mappings"][mapping]
        roles = {s["role"] for s in row["stages"]}
        group = (unit, mapping)
        weight = op.operands[1]
        previous = last_weight.get(group)
        resident = (row["weight_slots"] and "load_weights" in roles) or "rhs" in row.get("retained_inputs", ())
        if (previous and previous[0] is weight and resident
                and all(ir.op_name(use.operation) == TILE and use.index == 1 for use in weight.uses)):
            candidates.append({"kind": "retain_weight", "producer": previous[1], "consumer": site,
                               "unit": unit, "mapping": mapping})
        if len(op.operands) == 3 and {"load_seed", "next_product"} <= roles:
            seed = op.operands[2]
            if seed in partials and partials[seed][0] == group and seed.has_one_use():
                candidates.append({"kind": "retain_rounded_partial", "producer": partials[seed][1],
                                   "consumer": site, "unit": unit, "mapping": mapping})
        last_weight[group] = (weight, site)
        partials[op.results[0]] = (group, site)
        site += 1
    return candidates


def reuse_options(function, designs, program_key):
    """Give each legal residency edge an identity tied to this exact program."""
    return [{"id": canonical_sha256([program_key, row]), **row}
            for row in reuse_candidates(function, designs)]


def select_reuse(module, options, selection):
    """Record backend residency requests without changing the ordered tile computations."""
    from merlin.compiler.placement import PlacementError

    ids = {row["id"]: row for row in options}
    if (not isinstance(selection, list) or any(not isinstance(key, str) or key not in ids for key in selection)
            or len(set(selection)) != len(selection)):
        raise PlacementError("tile reuse selection references unknown or duplicate candidates")
    rows = [ids[key] for key in selection]
    if rows:
        module.attributes[REUSE] = builtin.ArrayAttr([
            builtin.DictionaryAttr({
                key: builtin.IntegerAttr(value, 64) if type(value) is int else builtin.StringAttr(value)
                for key, value in row.items()
            })
            for row in rows
        ])
    return rows


def verify_reuse(module, designs):
    """Recheck every explicit request against the selected design and actual SSA edges."""
    if REUSE not in module.attributes:
        return
    value = module.attributes[REUSE]
    if not isinstance(value, builtin.ArrayAttr):
        raise InterfaceError("tile reuse requires an array of residency requests")
    tiles = [op for op in ir.entry_function(module).body.block.ops if ir.op_name(op) == TILE]
    rows = []
    for row in value:
        if not isinstance(row, builtin.DictionaryAttr) or set(row.data) != set(REUSE_FIELDS):
            raise InterfaceError("malformed tile reuse request")
        record = {}
        for key, field in row.data.items():
            if key in REUSE_INDICES and isinstance(field, builtin.IntegerAttr):
                record[key] = field.value.data
            elif key not in REUSE_INDICES and isinstance(field, builtin.StringAttr):
                record[key] = field.data
            else:
                raise InterfaceError("malformed tile reuse request")
        if (record["kind"] not in {"retain_weight", "retain_rounded_partial"}
                or not 0 <= record["producer"] < record["consumer"] < len(tiles)):
            raise InterfaceError("invalid tile reuse kind or tile indices")
        for index in REUSE_INDICES:
            attrs = tiles[record[index]].attributes
            if any(attrs[key].data != record[key] for key in ("unit", "mapping")):
                raise InterfaceError("tile reuse request crosses units or mappings")
        rows.append(record)

    if len({row["id"] for row in rows}) != len(rows) or any(not is_sha256(row["id"]) for row in rows):
        raise InterfaceError("tile reuse requests need distinct candidate IDs")
    if designs is not None:
        legal = reuse_candidates(ir.entry_function(module), designs)
        if any({key: row[key] for key in REUSE_FIELDS if key != "id"} not in legal for row in rows):
            raise InterfaceError("tile reuse request does not match a legal residency edge")


def _source_tiles(module, designs, recipe, mappings=None):
    units = {d.name: d for d in designs}
    for op in module.walk():
        if ir.op_name(op) not in SOURCES:
            continue
        attrs = {k: getattr(op.attributes.get(k), "data", None) for k in PINS}
        design = units.get(attrs["unit"])
        if design is None:
            raise InterfaceError("source tile requires a configured design")
        verify_tile(op, design)
        if mappings is not None and attrs["mapping"] not in mappings:
            raise InterfaceError("source tile mapping is unavailable from the selected compiler")
        if ir.op_name(op) == SOURCE and (not recipe or any(
                recipe.get(k) != attrs[k] for k in ("design_sha256", "mapping", "contract_sha256"))):
            raise InterfaceError("source tile requires its bound numerical recipe")
        yield op, design, attrs


def verified_tile_values(module, designs, recipe, mappings=None):
    """Extend admission only to the SSA values covered by a selected tile contract."""
    return frozenset(value for op, _, _ in _source_tiles(module, designs, recipe, mappings)
                     for value in (*op.operands, *op.results))


def arithmetic_identity(design, mapping):
    """What a tile computes, apart from where it runs: its executable tensor ABI and declared reduction policy.

    Two mappings with the same identity are evaluated by the same independent reference on the same
    operand words. A mapping without an executable virtual tile has no identity and never substitutes.
    """
    from dataclasses import asdict

    from merlin.contracts.dialects.virtual import virtual_tile_signatures

    signature = virtual_tile_signatures(design).get(mapping)
    if signature is None:
        return None
    return canonical_sha256({"signature": asdict(signature), "policy": design.reduction_policy(mapping)})


def tile_routes(op, designs, identities=None):
    """The declared (unit, mapping) of a bound source tile, then every other one that computes the same words.

    A route must declare the same arithmetic identity, accept the tile's operand and result types, and
    issue no instruction its design forbids. The declared route is listed first even when its design is
    not among ``designs``; materialization refuses it then, as before. ``identities`` caches
    ``arithmetic_identity`` by (unit, mapping) across the tiles of one program.
    """
    from merlin.contracts.isa.policy import ForbiddenInstruction, forbidden, instruction_uses, refuse

    unit, mapping = (getattr(op.attributes.get(key), "data", None) for key in ("unit", "mapping"))
    routes = [(unit, mapping)]
    identities = {} if identities is None else identities

    def identity_of(design, name):
        if (design.name, name) not in identities:
            identities[design.name, name] = arithmetic_identity(design, name)
        return identities[design.name, name]

    source = next((d for d in designs if d.name == unit), None)
    if source is None or mapping not in source.software["mappings"]:
        return routes
    identity = identity_of(source, mapping)
    if identity is None:
        return routes
    operands, results = [v.type for v in op.operands], [v.type for v in op.results]
    for design in designs:
        for name in design.software["mappings"]:
            if (design.name, name) == (unit, mapping) or identity_of(design, name) != identity:
                continue
            try:
                inputs, output = _types(design, name, len(operands) == 3)
                refuse(forbidden(design), instruction_uses(design, name), what=f"tile {name}")
            except (InterfaceError, ForbiddenInstruction):
                continue
            if operands == inputs and results == [output]:
                routes.append((design.name, name))
    return routes


def materialize_tiles(module, designs, recipe, routes=None):
    """Bind each source tile to its declared unit, or to the route placement chose for it.

    ``routes`` lists one (unit, mapping) per ``SOURCE`` tile in program order. A route other than the
    declared one must compute the declared arithmetic identity. Other bound sources keep their declared unit.
    """
    sources = list(_source_tiles(module, designs, recipe))
    if routes is not None and len(routes) != sum(ir.op_name(op) == SOURCE for op, _, _ in sources):
        raise InterfaceError("tile routes differ from the bound source tiles")
    chosen = iter(routes or ())
    units = {d.name: d for d in designs}
    bound = []
    for op, design, attrs in sources:
        routed = routes is not None and ir.op_name(op) == SOURCE
        unit, mapping = next(chosen) if routed else (attrs["unit"], attrs["mapping"])
        target = units.get(unit)
        if target is None or mapping not in target.software["mappings"]:
            raise InterfaceError(f"tile route {unit}.{mapping} has no configured design")
        moved = (unit, mapping) != (attrs["unit"], attrs["mapping"])
        if moved and (arithmetic_identity(design, attrs["mapping"]) is None
                      or arithmetic_identity(target, mapping) != arithmetic_identity(design, attrs["mapping"])):
            raise InterfaceError(f"tile route {unit}.{mapping} does not compute the bound arithmetic")
        replacement = tile_op(target, mapping, op.operands, name=SOURCES[ir.op_name(op)],
                              configuration=op.attributes.get("configuration"))
        Rewriter.replace_op(op, replacement)
        bound.append({**attrs, "route": {"unit": unit, "mapping": mapping}} if moved else attrs)
    return bound


def bind_maps(function, designs):
    """Bind each top-level elementwise ``linalg.generic`` whose body is a scalar function of its input element alone
    and whose result on every input word is a declared map's table.

    Returns the bound pins and the table words, by ``(unit, mapping)``, the reference evaluates them with.
    """
    from merlin.verification.tile import map_engine

    maps = [(d, m) for d in designs for m in d.software["mappings"] if d.is_map(m)]
    bound, tables = [], {}
    for op in list(function.body.block.ops):
        if not maps or not _elementwise(op) or not _scalar(op):
            continue
        words = None
        for design, mapping in maps:
            if ([v.type for v in op.inputs], [r.type for r in op.results]) != _map_types(design, mapping):
                continue
            words = _words(op) if words is None else words
            try:
                map_engine(design, mapping).check_table(words)
            except ValueError:
                continue
            Rewriter.replace_op(op, tile_op(design, mapping, list(op.inputs)))
            bound.append(_pins(design, mapping))
            tables[(design.name, mapping)] = words
            break
    return bound, tables


def _elementwise(op):
    from xdsl.ir.affine import AffineMap

    from merlin.compiler.normalize.fusion import parallel

    return (parallel(op) and len(op.inputs) == len(op.outputs) == 1
            and all(m.data == AffineMap.identity(m.data.num_dims) for m in op.indexing_maps)
            and not op.body.blocks[0].args[1].uses and op.inputs[0].type.get_shape() == op.results[0].type.get_shape())


def _scalar(op):
    body = list(op.body.walk())
    inside = {id(op.body.blocks[0].args[0])} | {id(r) for o in body for r in o.results}
    return all(o.name == "linalg.yield" or o.name.partition(".")[0] in ("arith", "math") for o in body) and all(
        id(v) in inside for o in body for v in o.operands)


def _words(op):
    """The op's result words for every 16-bit input word, in input order, or ``b""`` if it has no reference."""
    import numpy as np

    from merlin.verification import reference

    value = op.inputs[0].type
    dtype = np.dtype(reference.storage_dtype(str(value.element_type)))
    if dtype.itemsize != 2:
        return b""
    shape = value.get_shape()
    inputs = np.resize(np.arange(1 << 16, dtype="<u2"), -(-(1 << 16) // prod(shape)) * prod(shape))
    results = []
    try:
        for chunk in inputs.view(dtype).reshape(-1, *shape):
            env = {id(op.inputs[0]): chunk, id(op.outputs[0]): np.zeros(shape, dtype)}
            results.append(np.asarray(reference.evaluate_op(op, env)[0]).reshape(-1))
    except reference.ReferenceError:
        return b""
    return np.ascontiguousarray(np.concatenate(results)[:1 << 16]).view("<u2").tobytes()
