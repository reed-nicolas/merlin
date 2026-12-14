"""Single-exit schedules over verified bound tile sites."""


def tile_chains(design, ops, bound):
    rules = design.software.get("tile_chains", {})
    for start, attrs in bound.items():
        first = attrs["mapping"]
        if attrs["unit"] != design.name or first not in rules.get("starts", ()):
            continue
        mappings = [first]
        for end in range(start + 1, len(ops)):
            current = bound.get(end)
            if not current or current["unit"] != design.name:
                break
            mapping = current["mapping"]
            if mapping not in rules["next"].get(mappings[-1], ()):
                break
            if not all(value.has_one_use() and next(iter(value.uses)).operation is ops[end]
                       for value in ops[end - 1].results):
                break
            mappings.append(mapping)
            if mapping in rules["exits"] and len(ops[end].results) == 1:
                indices = list(range(start, end + 1))
                yield {"ops": indices, "mapping": first, "exit": None,
                       "whole_program": start == 0 and end == len(ops) - 2 and ops[-1].name == "func.return",
                       "parameters": {"chain": list(mappings)},
                       "derivation": {"constituent_roots": indices}}
