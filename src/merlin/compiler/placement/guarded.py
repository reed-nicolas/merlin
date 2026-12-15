"""Select optional implementations of closed intervals in a placed SSA program."""

from collections.abc import Callable
from dataclasses import dataclass

from merlin.runtime.view_map import backing_slot


@dataclass(frozen=True)
class Alternative:
    name: str
    pattern: tuple
    start: int
    inputs: tuple
    admit: Callable


def select_guarded(program, alternatives):
    """Match ordered ports, including any proof-only prefix before the replacement."""
    commands, regions = program["instructions"], program["regions"]
    aliases = program.get("affine_views", {})
    positions = {key: i for i, region in enumerate(regions) for key in region["operations"]}
    exposed = set(program["returns"]) | {backing_slot(key, aliases) for key in aliases}
    last = {slot: i for i, cmd in enumerate(commands) for slot in cmd["reads"]}
    selected = []
    available = 0
    for offset, command in enumerate(commands):
        for rule in alternatives:
            if offset + rule.start < available or command["op"] != rule.pattern[0][0]:
                continue
            rows = commands[offset:offset + len(rule.pattern)]
            if len(rows) != len(rule.pattern):
                continue
            slots = {}
            for row, (op, target, reads, writes) in zip(rows, rule.pattern, strict=True):
                if ((row["op"], row["target"]) != (op, target)
                        or len(row["reads"]) != len(reads) or len(row["writes"]) != len(writes)):
                    break
                pairs = zip((*reads, *writes), (*row["reads"], *row["writes"]), strict=True)
                if any(slots.setdefault(key, slot) != slot or slot in aliases for key, slot in pairs):
                    break
            else:
                if len(set(slots.values())) != len(slots):
                    continue
                members = rows[rule.start:]
                first, end = (positions[row["key"]] for row in (members[0], members[-1]))
                keys = [k for region in regions[first:end+1] for k in region["operations"]]
                private = {slot for row in members[:-1] for slot in row["writes"]}
                stop = offset + len(rows)
                inputs = [slots[name] for name in rule.inputs]
                if (keys != [row["key"] for row in members] or private & exposed
                        or any(last.get(slot, -1) >= stop for slot in private)
                        or private.intersection(inputs) or regions[end]["outputs"] != rows[-1]["writes"]):
                    continue
                proof = rule.admit(rows, slots)
                if proof is None:
                    continue
                selected.append(dict(name=rule.name, first=first, last=end, inputs=inputs,
                                     outputs=regions[end]["outputs"], proof=proof))
                available = stop
                break
    return selected
