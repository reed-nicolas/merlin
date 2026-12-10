"""Match target-declared source families on verified tensor SSA."""

from xdsl.dialects.builtin import ArrayAttr, MemRefType, StringAttr, TensorType
from xdsl.dialects.tensor import EmptyOp
from xdsl.ir import BlockArgument, OpResult
from xdsl.ir.affine import AffineConstantExpr, AffineDimExpr, AffineMap
from xdsl.traits import Pure, is_side_effect_free

from merlin.compiler.frontend.ir import operation_shape
from merlin.contracts.model import canonical


def _sites(op):
    tags = op.attributes.get("prov.original_sites", ArrayAttr(()))
    if isinstance(tags, ArrayAttr) and all(isinstance(tag, StringAttr) and tag.data for tag in tags):
        return tuple(tag.data for tag in tags)
    return None


def _tensor(value, fmt):
    typ = value.type
    if (isinstance(typ, TensorType) and fmt.get("name") == f"{typ.element_type}.raw"
            and all(d > 0 for d in typ.get_shape())):
        return typ.get_shape()
    return None


def _projection(value, mapping, shape, axis, fmt, allowed):
    side = _tensor(value, fmt)
    rank = len(shape)
    if side == shape and mapping == AffineMap.identity(rank) and "identity" in allowed:
        return "identity"
    if side is None or "feature" not in allowed or mapping.num_dims != rank or mapping.num_symbols:
        return None
    dim = AffineDimExpr(axis)
    if side == (shape[axis],) and mapping.results == (dim,):
        return "feature"
    if (len(side) == len(mapping.results) == rank and side[axis] == shape[axis] and mapping.results[axis] == dim
            and all(side[i] == 1 and (expr == AffineConstantExpr(0) or
                                     shape[i] == 1 and expr == AffineDimExpr(i))
                    for i, expr in enumerate(mapping.results) if i != axis)):
        return "feature"
    return None


def _family(start, family, *, boundary, positions, axis, formats, frontiers):
    current = start
    members = []
    binding = None
    site = None
    flow = family["flow"]
    src = family["source"]
    block = start.owner if isinstance(start, BlockArgument) else start.owner.parent_block()
    for body in family["stages"]:
        use = current.get_unique_use()
        if use is None:
            return None
        op = use.operation
        source = op.attributes.get("prov.aten")
        tags = _sites(op)
        if (op.name != "linalg.generic" or op.parent_block() is not block
                or len(op.results) != 1 or len(op.outputs) != 1 or op.results[0].type != op.outputs[0].type
                or not isinstance(source, StringAttr) or source.data != src or not tags or len(tags) != 1):
            return None
        if site is not None and tags != site:
            return None
        site = tags
        output = op.outputs[0]
        shape = _tensor(current, formats[flow["input_format"]])
        body_block = op.body.block
        if (not shape or _tensor(op.results[0], formats[flow["output_format"]]) != shape
                or not isinstance(output, OpResult) or not isinstance(output.owner, EmptyOp)
                or output.owner.parent_block() is not block or positions[output.owner] >= positions[op]
                or not output.has_one_use() or output.owner.operands
                or len(body_block.args) != len(op.operands) or body_block.args[-1].uses
                or len(op.inputs) != len(set(op.inputs))
                or len(op.iterator_types) != len(shape)
                or any(it.data.value != "parallel" for it in op.iterator_types)):
            return None
        local = set(body_block.args[:-1])
        for child in body_block.ops:
            if (child.regions or any(value not in local for value in child.operands)
                    or child.name != "linalg.yield" and not is_side_effect_free(child)):
                return None
            local.update(child.results)
        inputs = list(op.inputs)
        if current not in inputs:
            return None
        incoming = inputs.index(current)
        maps = [attr.data for attr in op.indexing_maps]
        identity = AffineMap.identity(len(shape))
        if (len(maps) != len(op.operands) or maps[incoming] != identity or maps[-1] != identity
                or canonical(operation_shape(op, op.operands)[-1]) != canonical(body)):
            return None
        if not members:
            ports = family["sides"].get(str(incoming))
            if ports is None or len(inputs) != len(ports) + 1:
                return None
            sides = []
            for i, value in enumerate(inputs):
                if i == incoming:
                    continue
                if (value in frontiers or (value.owner is not block
                                          and positions.get(value.owner, boundary) >= boundary)):
                    return None
                port = ports[str(i)]
                projection = _projection(value, maps[i], shape, axis, formats[port["format"]], port["projections"])
                if projection is None:
                    return None
                ref = f"arg:{value.index}" if value.owner is block else f"op:{positions[value.owner]}:{value.index}"
                sides.append({"input": i, "value": ref, "projection": projection})
            binding = {"flow_input": incoming, "sides": sides}
        elif inputs != [current]:
            return None
        current = op.results[0]
        members.append(positions[op])
    return current, {**binding, "ops": members}


def _pure(op):
    return is_side_effect_free(op) or (
        op.name == "linalg.generic" and all(not isinstance(v.type, MemRefType) for v in op.operands)
        and all(is_side_effect_free(child) for child in list(op.body.block.ops)[:-1])
    )


def family_prefixes(start, families, *, ops, positions, boundary, axis, formats, frontiers):
    """Follow complete source families from an SSA value."""
    current = start
    begin = boundary + 1
    while True:
        matches = [(key, match) for key, family in families.items()
                   if (match := _family(current, family, boundary=boundary, positions=positions,
                                        axis=axis, formats=formats, frontiers=frontiers)) is not None]
        if len(matches) != 1:
            return
        key, (current, binding) = matches[0]
        end = binding["ops"][-1] + 1
        if any(i not in binding["ops"] and not _pure(ops[i]) for i in range(begin, end)):
            return
        begin = end
        yield current, {"family": key, **binding}


def _producer(op, spec, fmt):
    site = op.attributes.get("prov.region_id")
    if (op.name == "builtin.unregistered" or not op.has_trait(Pure) or len(op.results) != 1
            or site is not None and (not isinstance(site, StringAttr) or not site.data)
            or _sites(op) is None
            or len(op.operands) not in (spec["operands"], spec["operands"] + (spec["bias_operand"] is not None))):
        return None
    result = op.results[spec["result"]]
    shape = _tensor(result, fmt)
    if not shape or not -len(shape) <= spec["feature_axis"] < len(shape):
        return None
    axis = spec["feature_axis"] % len(shape)
    if len(op.operands) > spec["operands"] and _tensor(op.operands[spec["bias_operand"]], fmt) != (shape[axis],):
        return None
    return result, axis


def declared_regions(design, ops, positions, bindings):
    """Collect producer roots before considering the boundary of any chain."""
    table = design.software.get("epilogue_families", {})
    paths = design.numerics.get("readouts", {})
    formats = design.numerics["formats"]
    roots = {}
    frontiers = set()
    for index, op in enumerate(ops):
        for mapping, name, binding in bindings:
            epilogue = binding["epilogue"]
            spec = epilogue["producers"].get(op.name)
            if spec is None:
                continue
            producer = _producer(op, spec, formats[paths[name]["output"]])
            if producer is not None:
                roots.setdefault(index, []).append((mapping, name, binding, *producer))
                frontiers.add(producer[0])

    for index, choices in roots.items():
        seen = set()
        for mapping, name, binding, start, axis in choices:
            tile = design.tile_storage(mapping)
            if not tile["fits"]:
                continue
            families = {key: table[key] for key in binding["epilogue"]["families"]}
            members, chain = [index], []

            def region():
                return {"mapping": mapping, "exit": name, "fields": binding, "ops": list(members),
                        "parameters": {"epilogue": list(chain)}, "tile_storage": tile,
                        "original_sites": sorted({tag for i in members for tag in _sites(ops[i])})}
            yield index, region()
            for value, step in family_prefixes(start, families, ops=ops, positions=positions, boundary=index,
                                               axis=axis, formats=formats, frontiers=frontiers):
                members.extend(step["ops"])
                chain.append(step)
                seen.add(value)
                yield index, region()
        frontiers.update(seen)
