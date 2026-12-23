"""Discover regions of static moves that write device tiles."""

from dataclasses import asdict

from xdsl.dialects import func
from xdsl.ir import Block, Region

from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.moves import SETUP, elements, is_move, mapping, recognize, reorders, trace


def groups(ops, declared):
    """Connected moves of one declared element type, in operation order."""
    parent = {op: op for op in ops if is_move(op) and str(op.results[0].type.element_type) in declared}

    def find(op):
        while parent[op] is not op:
            parent[op] = op = parent[parent[op]]
        return op

    for op in parent:
        for value in op.operands:
            if value.owner in parent:
                parent[find(op)] = find(value.owner)
    found = {}
    for op in parent:
        found.setdefault(find(op), []).append(op)
    return list(found.values())


def boundary(members):
    """The tensors that the moves read, the results that others read, and the constants that they fill with."""
    inside, setup, sources = set(members), {}, {}
    pending = [value for op in members for value in op.operands]
    for value in pending:  # Setup operands join the list while it is read.
        if isinstance(value.owner, SETUP):
            setup[value.owner] = None
            pending.extend(value.owner.operands)
        elif value.owner not in inside:
            sources[value] = None
    results = [value for op in members for value in op.results
               if any(use.operation not in inside for use in value.uses)]
    return list(sources), results, list(setup)


def computation(members, positions):
    """Clone the moves with the constants that they fill with. Each keeps the names of the source calls that it is."""
    sources, results, setup = boundary(members)
    block = Block(arg_types=[value.type for value in sources])
    values = dict(zip(sources, block.args, strict=True))
    for op in sorted((*setup, *members), key=positions.__getitem__):
        copy = op.clone(values)
        copy.attributes = {key: value for key, value in op.attributes.items() if key == "prov.original_sites"}
        block.add_op(copy)
    block.add_op(func.ReturnOp(*(values[value] for value in results)))
    return sources, results, Region(block)


def regions(design, ops):
    """Moves that bring the elements of a tile together. A tile of whole source rows stays a host slice."""
    positions = {op: index for index, op in enumerate(ops)}
    matches = []
    for name in design.software.get("move_mappings", {}):
        for members in groups(ops, elements(design, name)):
            last = positions[members[-1]]
            try:
                sources, results, body = computation(members, positions)
                users = [use.operation for value in results for use in value.uses if use.operation not in members]
                if not sources or not results or any(positions.get(op, -1) < last for op in users):
                    continue
                maps = trace(body.block)
                moves = recognize(body.block, maps)
                mapping(design, name, moves)
            except InterfaceError:
                continue
            if reorders(maps):
                matches.append({"ops": [positions[op] for op in members], "mapping": name, "exit": moves.element,
                                "parameters": {"moves": asdict(moves) | {
                                    key: [list(shape) for shape in getattr(moves, key)]
                                    for key in ("inputs", "results")}},
                                "original_sites": list(dict.fromkeys(attr.data for op in members
                                    if (attr := op.attributes.get("prov.region_id")) is not None))})
    return matches
