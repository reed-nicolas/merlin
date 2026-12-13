"""Bounded exact covers of dispatch candidates. Costs compare a single substitution in a common baseline."""

from collections import defaultdict

from merlin.common.digest import canonical_sha256 as digest


def _components(sites, rows):
    position = {name: i for i, name in enumerate(sites)}
    end = list(range(len(sites)))
    owner = {}
    anchored = defaultdict(list)
    for row in rows:
        roots = sorted(position[name] for name in row["sites"])
        first, last = roots[0], roots[-1]
        end[first] = max(end[first], last)
        anchored[first].append(row)
        for op in row["ops"]:
            other = owner.setdefault(op, first)
            a, b = sorted((first, other))
            end[a] = max(end[a], b)
    first = 0
    while first < len(sites):
        last = end[first]
        i = first
        while i <= last:
            last = max(last, end[i])
            i += 1
        yield sites[first : last + 1], [r for j in range(first, last + 1) for r in anchored[j]]
        first = last + 1


def _class(members, rows):
    pos = {name: i for i, name in enumerate(members)}
    op_ids = {x: i for i, x in enumerate(sorted({x for r in rows for x in r["ops"]}))}
    values, tokens, signatures = {}, {}, []

    def key(row):
        return ([pos[s] for s in row["sites"]], row["family"], [op_ids[i] for i in row["ops"]])

    for row in sorted(rows, key=key):
        wires = [[values.setdefault(v, len(values)) for v in row[role]] for role in ("inputs", "outputs")]
        signature = [key(row), wires]
        tokens[row["id"]] = digest(signature)
        signatures.append(signature)
    return digest(["merlin.dispatch_component.v1", signatures]), tokens


def _options(members, rows, initial, tokens, limit):
    def option(ids):
        return digest(sorted(tokens[i] for i in ids))

    options = {option(initial): initial}
    by_site = defaultdict(list)
    for row in rows:
        for name in row["sites"]:
            by_site[name].append(row)
    baseline_rows = [r for r in rows if r["id"] in initial]
    for row in sorted(rows, key=lambda r: (-len(r["sites"]), -len(r["ops"]))):
        # Give a joint dispatch a chance before host/device combinations exhaust the budget.
        replaced = [r for r in baseline_rows if not set(row["sites"]).isdisjoint(r["sites"])]
        if {s for r in replaced for s in r["sites"]} != set(row["sites"]):
            continue
        kept = [r for r in baseline_rows if r not in replaced]
        if any(not set(row["ops"]).isdisjoint(r["ops"]) for r in kept):
            continue
        ids = [r["id"] for r in kept] + [row["id"]]
        if len(options) < limit:
            options.setdefault(option(ids), ids)
        if len(options) == limit:
            break
    stack = [(frozenset(), frozenset(), ())]
    budget = max(32, 4 * limit * (len(members) + len(rows)))
    while stack and budget:
        covered, busy, ids = stack.pop()
        budget -= 1
        if len(covered) == len(members):
            token = option(ids)
            if token not in options and len(options) == limit:
                return options, False
            options.setdefault(token, list(ids))
            continue
        name = next(s for s in members if s not in covered)
        for row in reversed(by_site[name]):
            if covered.isdisjoint(row["sites"]) and busy.isdisjoint(row["ops"]):
                stack.append((covered.union(row["sites"]), busy.union(row["ops"]), (*ids, row["id"])))
    return options, not stack


def comparisons(sites, rows, baseline, limit):
    """Enumerate component alternatives around a valid baseline, including bounded-search status."""
    initial_ids = set(baseline)
    reports = []
    for members, candidates in _components(sites, rows):
        kind, tokens = _class(members, candidates)
        initial = [r["id"] for r in candidates if r["id"] in initial_ids]
        options, complete = _options(members, candidates, initial, tokens, limit)
        reports.append(
            {
                "class": kind,
                "sites": members,
                "baseline": next(iter(options)),
                "options": options,
                "complete_for_candidates": complete,
            }
        )
    return reports


def _ordered(rows):
    producer = {value: row["id"] for row in rows for value in row["outputs"]}
    waits = {row["id"]: {producer[v] for v in row["inputs"] if v in producer} - {row["id"]} for row in rows}
    while waits:
        ready = [key for key, needs in waits.items() if needs.isdisjoint(waits)]
        if not ready:
            return False
        for key in ready:
            del waits[key]
    return True


def select_cover(sites, rows, baseline, limit=64):
    """Choose among a target's proved covers of ``sites``, starting from its ``baseline`` cover.

    A row's sites need not be adjacent, but a cover whose rows cannot run in some order is refused.
    Each component keeps the cover with the most operations off the host, then the fewest
    device dispatches. A tie keeps the baseline.
    """
    by_id = {row["id"]: row for row in rows}
    initial = [by_id[i] for i in baseline if i in by_id]
    ops = [op for row in initial for op in row["ops"]]
    if (len(by_id) != len(rows) or len(initial) != len(baseline) or len(set(ops)) != len(ops)
            or sorted(name for row in initial for name in row["sites"]) != sorted(sites)
            or not set(sites).issuperset(name for row in rows for name in row["sites"])):
        raise ValueError("target covers need distinct IDs and a baseline that covers each site once")

    def rank(ids):
        device = [by_id[i] for i in ids if by_id[i]["unit"] != "host"]
        return -len({op for row in device for op in row["ops"]}), len(device)

    distinct = [{**row, "family": [row["family"], row["id"]]} for row in rows]
    return [i for c in comparisons(sites, distinct, baseline, limit)
            for i in min((ids for ids in c["options"].values() if _ordered([by_id[i] for i in ids])), key=rank)]
