"""The regions of static moves that a backend marked in its capture, proved again after every rewrite.

A mark is data. It names a region of the entry block, the mapping that the backend wants for it, and the digest of what
the region copies. The operation that makes output k says so. A rewrite can fuse, drop, or cut marked operations, so
nothing here trusts a mark: a region is a candidate only when the operations that still carry it copy the same elements
to the same outputs. Any other region stays on the host.

The digest numbers the elements of the tensors that the region reads, in the order in which its operations first use
them, so two of these tensors could trade places without a change of the digest. The mark therefore also says in which
order the program makes them. The placed call takes the operands that the operations have when they are placed. What an
operation outside the region computes is not part of the mark, and only a check of its values shows a change of that.
A region that lost all its marks leaves no refusal, since nothing names it. The backend knows how many it marked.
"""

from dataclasses import asdict

from xdsl.dialects import func
from xdsl.dialects.builtin import DenseArrayBase, DictionaryAttr, IntegerAttr, StringAttr, i64
from xdsl.ir import Block, Region

from merlin.common.placed_ir import REGION
from merlin.compiler.interface import InterfaceError
from merlin.compiler.interface.moves import SETUP, mapping, recognize

_NONE = DenseArrayBase.from_list(i64, [])


def computation(members, outputs):
    """The tensors that the moves read, and a clone of the moves with the constants that they fill with."""
    inside, needed, sources = set(members), dict.fromkeys(members), {}
    pending = [value for op in members for value in op.operands]
    for value in pending:  # The operands of the setup join the list while it is read.
        if isinstance(value.owner, SETUP):
            needed[value.owner] = None
            pending.extend(value.owner.operands)
        elif value.owner not in inside:
            sources[value] = None
    block = Block(arg_types=[value.type for value in sources])
    values = dict(zip(sources, block.args, strict=True))
    for op in members[0].parent_block().ops:
        if op in needed:
            copy = op.clone(values)
            copy.attributes = {key: value for key, value in op.attributes.items() if key == "prov.original_sites"}
            block.add_op(copy)
    block.add_op(func.ReturnOp(*(values[value] for value in outputs)))
    return list(sources), Region(block)


def _made(sources, block):
    """The number of operations before the one that makes each source, and -1 for a source from outside the block."""
    places = {op: place for place, op in enumerate(block.ops)}
    return [places.get(value.owner, -1) for value in sources]


def _order(sources, block):
    """The rank of each source by the place where the program makes it."""
    ranked = sorted(range(len(sources)), key=lambda n, made=_made(sources, block): (made[n], sources[n].index))
    return DenseArrayBase.from_list(i64, sorted(range(len(sources)), key=ranked.__getitem__))


def mark(members, outputs, group, name):
    """Mark the moves of one region for a move mapping of the design."""
    sources, body = computation(members, outputs)
    region = {"group": IntegerAttr(group, i64), "mapping": StringAttr(name),
              "sha256": StringAttr(recognize(body.block).sha256), "sources": _order(sources, members[0].parent_block())}
    for op in members:
        made = [k for k, value in enumerate(outputs) if value.owner is op]
        op.attributes[REGION] = DictionaryAttr(
            region | ({"outputs": DenseArrayBase.from_list(i64, made)} if made else {}))


def restate(copies):
    """Give the marks of a part of a program, whose arguments have an order of their own, the order of its sources.

    COPIES maps the operations of the program to those of the part. A region whose sources traded places in the program
    gets no order, so it stays refused.
    """
    groups = {}
    for op, copy in copies.items():
        if isinstance(row := op.attributes.get(REGION), DictionaryAttr):
            groups.setdefault(row.data.get("group"), []).append((op, copy))
    for rows in groups.values():
        before, after = (_order(computation(members, ())[0], members[0].parent_block()) for members in zip(*rows))
        for op, copy in rows:
            row = op.attributes[REGION].data
            copy.attributes[REGION] = DictionaryAttr(row | {"sources": after if row.get("sources") == before else _NONE})


def marked_outputs(members):
    """The values that the marks number as the outputs of their region, in order."""
    made = [(k, op.results[0]) for op in members if (outputs := op.attributes[REGION].data.get("outputs")) is not None
            for k in outputs.get_values()]
    if not made or sorted(k for k, _ in made) != list(range(len(made))):
        raise InterfaceError("an output of the marked moves is missing or doubled")
    return [value for _, value in sorted(made, key=lambda row: row[0])]


def _proved(design, block, members):
    marks, inside = [op.attributes[REGION] for op in members], set(members)
    if (not all(isinstance(row, DictionaryAttr) for row in marks)
            or not all(isinstance(row.data.get("outputs", _NONE), DenseArrayBase) for row in marks)
            or len(rows := {tuple(row.data.get(key) for key in ("group", "mapping", "sha256", "sources"))
                         for row in marks}) != 1
            or not all(map(isinstance, *rows, (IntegerAttr, StringAttr, StringAttr, DenseArrayBase)))):
        raise InterfaceError("the marks of a region name one group, one mapping, one digest, and one order of its "
                             "sources, and the outputs that their operations make")
    (_, name, digest, order), = rows
    if any(op.parent_block() is not block or len(op.results) != 1 for op in members):
        raise InterfaceError("marked moves have one result each and stand in the entry block")
    outputs = marked_outputs(members)
    outside = [(value, use.operation) for op in members for value in op.results for use in value.uses
               if use.operation not in inside]
    if any(value not in outputs for value, _ in outside):
        raise InterfaceError("a result of the marked moves is read, but it is no output")
    last = block.get_operation_index(members[-1])
    if any(block.get_operation_index(block.find_ancestor_op_in_block(op)) < last for _, op in outside):
        raise InterfaceError("an output is read before the last of the marked moves")
    sources, body = computation(members, outputs)
    if max(_made(sources, block), default=-1) > last:
        raise InterfaceError("a source of the marked moves is made after the last of them")
    moves = recognize(body.block)
    if moves.sha256 != digest.data:
        raise InterfaceError("the marked moves copy other elements than the backend marked")
    if _order(sources, block) != order:
        raise InterfaceError("the marked moves read their sources in another order than the backend marked")
    mapping(design, name.data, moves)
    return name.data, moves


def regions(design, ops):
    """The proved regions, and a refusal with its reason for each of the others."""
    found, matches, refusals = {}, [], []
    for index, root in enumerate(ops):
        for op in root.walk():
            if (row := op.attributes.get(REGION)) is not None:
                group = row.data.get("group") if isinstance(row, DictionaryAttr) else None
                found.setdefault(group, []).append((index, op))
    for rows in found.values():
        indices = list(dict.fromkeys(index for index, _ in rows))
        try:
            name, moves = _proved(design, ops[0].parent_block(), [op for _, op in rows])
        except InterfaceError as error:
            refusals.append({"root": indices[-1], "code": "marked_moves", "ops": indices, "reason": str(error)})
            continue
        matches.append({"ops": indices, "mapping": name, "exit": moves.element,
                        "parameters": {"moves": asdict(moves)},
                        "original_sites": list(dict.fromkeys(attr.data for _, op in rows
                            if (attr := op.attributes.get("prov.region_id")) is not None))})
    return matches, refusals
