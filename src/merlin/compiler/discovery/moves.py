"""The regions of static moves that a backend marked in its capture, proved again after every rewrite.

A mark is data. It names a region of the entry block, the mapping that the backend wants for it, and the digest of what
the region copies. The operation that makes output k says so. A rewrite can fuse, drop, or cut marked operations, so
nothing here trusts a mark: a region is a candidate only when the operations that still carry it copy the same elements
to the same outputs. Any other region stays on the host.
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


def mark(members, outputs, group, name):
    """Mark the moves of one region for a move mapping of the design."""
    region = {"group": IntegerAttr(group, i64), "mapping": StringAttr(name),
              "sha256": StringAttr(recognize(computation(members, outputs)[1].block).sha256)}
    for op in members:
        made = [k for k, value in enumerate(outputs) if value.owner is op]
        op.attributes[REGION] = DictionaryAttr(
            region | ({"outputs": DenseArrayBase.from_list(i64, made)} if made else {}))


def marked_outputs(members):
    """The values that the marks number as the outputs of their region, in order."""
    made = [(k, op.results[0]) for op in members if (outputs := op.attributes[REGION].data.get("outputs")) is not None
            for k in outputs.get_values()]
    if not made or sorted(k for k, _ in made) != list(range(len(made))):
        raise InterfaceError("an output of the marked moves is missing or doubled")
    return [value for _, value in sorted(made, key=lambda row: row[0])]


def _proved(design, block, members):
    data, inside = members[0].attributes[REGION].data, set(members)
    if (not all(isinstance(data.get(key), StringAttr) for key in ("mapping", "sha256"))
            or not all(isinstance(op.attributes[REGION].data.get("outputs", _NONE), DenseArrayBase) for op in members)):
        raise InterfaceError("a mark names a mapping, a digest, and the outputs that its operation makes")
    if any(op.parent_block() is not block for op in members):
        raise InterfaceError("marked moves have to be in the entry block")
    outputs = marked_outputs(members)
    outside = [(value, use.operation) for op in members for value in op.results for use in value.uses
               if use.operation not in inside]
    if any(value not in outputs for value, _ in outside):
        raise InterfaceError("a result of the marked moves is read, but it is no output")
    last = block.get_operation_index(members[-1])
    if any(block.get_operation_index(block.find_ancestor_op_in_block(op)) < last for _, op in outside):
        raise InterfaceError("an output is read before the last of the marked moves")
    moves = recognize(computation(members, outputs)[1].block)
    if moves.sha256 != data["sha256"].data:
        raise InterfaceError("the marked moves copy other elements than the backend marked")
    mapping(design, data["mapping"].data, moves)
    return moves


def regions(design, ops):
    """The proved regions, and a refusal with its reason for each of the others."""
    found, matches, refusals = {}, [], []
    for index, root in enumerate(ops):
        for op in root.walk():
            if (region := op.attributes.get(REGION)) is not None:
                if not isinstance(region, DictionaryAttr):
                    region = op.attributes[REGION] = DictionaryAttr({})
                key = DictionaryAttr({name: value for name, value in region.data.items() if name != "outputs"})
                found.setdefault(key, []).append((index, op))
    for key, rows in found.items():
        indices, name = list(dict.fromkeys(index for index, _ in rows)), getattr(key.data.get("mapping"), "data", None)
        try:
            moves = _proved(design, ops[0].parent_block(), [op for _, op in rows])
        except InterfaceError as error:
            refusals.append({"root": indices[-1], "code": "marked_moves", "mapping": name, "ops": indices,
                             "reason": str(error)})
            continue
        matches.append({"ops": indices, "mapping": name, "exit": moves.element,
                        "parameters": {"moves": asdict(moves)},
                        "original_sites": list(dict.fromkeys(attr.data for _, op in rows
                            if (attr := op.attributes.get("prov.region_id")) is not None))})
    return matches, refusals
