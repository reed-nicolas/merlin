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
        branch_exits = []
        for end in range(start + 1, len(ops)):
            current = bound.get(end)
            if not current or current["unit"] != design.name:
                break
            mapping = current["mapping"]
            previous = mappings[-1]
            results = ops[end - 1].results
            observable = previous in rules.get("side_results", ())
            follows = mapping in rules["next"].get(previous, ()) and all(
                value in ops[end].operands and (observable or value.has_one_use()) for value in results)
            branch = (mapping == first and first in rules.get("shared_input", ())
                      and previous in rules["exits"] and len(results) == 1 and results[0].uses
                      and len(ops[end].operands) == 1 and tuple(ops[end].operands) == tuple(ops[start].operands))
            required = rules.get("joins", {}).get(mapping)
            joins = (required == previous and len(branch_exits) == 1 and branch_exits[0][0] == required
                     and len(results) == 1 and len(ops[end].operands) == 2
                     and set(ops[end].operands) == {branch_exits[0][1], results[0]})
            if not (follows or branch or joins):
                break
            if branch:
                branch_exits.append((previous, results[0]))
            mappings.append(mapping)
            if complete and end != len(ops) - 1 - int(ops[-1].name == "func.return"):
                continue
            if mapping in rules["exits"] and len(ops[end].results) == 1:
                indices = list(range(start, end + 1))
                yield {"ops": indices, "mapping": first, "exit": None,
                       "parameters": {"chain": list(mappings)},
                       "derivation": {"constituent_roots": indices}}
            if joins:
                break
