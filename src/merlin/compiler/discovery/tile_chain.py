"""Schedules over verified bound tile sites with declared observable results."""


def tile_chains(design, ops, bound):
    rules = design.software.get("tile_chains", {})
    for start, attrs in bound.items():
        first = attrs["mapping"]
        if attrs["unit"] != design.name or first not in rules.get("starts", ()):
            continue
        complete = first in rules.get("program_only", ())
        if complete and start:
            continue
        mappings = [first]
        for end in range(start + 1, len(ops)):
            current = bound.get(end)
            if not current or current["unit"] != design.name:
                break
            mapping = current["mapping"]
            if mapping not in rules["next"].get(mappings[-1], ()):
                break
            observable = mappings[-1] in rules.get("side_results", ())
            if not all(value in ops[end].operands and (observable or value.has_one_use())
                       for value in ops[end - 1].results):
                break
            mappings.append(mapping)
            if complete and end != len(ops) - 1 - int(ops[-1].name == "func.return"):
                continue
            if mapping in rules["exits"] and len(ops[end].results) == 1:
                indices = list(range(start, end + 1))
                yield {"ops": indices, "mapping": first, "exit": None,
                       "parameters": {"chain": list(mappings)},
                       "derivation": {"constituent_roots": indices}}
