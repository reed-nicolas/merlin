"""Describe legal alternatives by their scalar computation, boundary tensors and neighboring work."""

from merlin.common.digest import canonical_sha256 as digest
from merlin.compiler.frontend.ir import operation_shape


def _shape(op, inputs):
    return digest(operation_shape(op, inputs))


def build_alternatives(ops, sites, menus, pairs, units):
    if not sites:
        return []
    block = ops[0].parent_block()
    names = {v: f"arg:{i}" for i, v in enumerate(block.args)}
    for i, op in enumerate(ops):
        names.update((v, f"op:{i}:{j}") for j, v in enumerate(op.results))
    operands, users, op_hash = {}, {v: [] for v in names}, {}
    for op in ops:
        explicit = list(op.operands)
        seen = set(explicit)
        captured = dict.fromkeys(
            v
            for child in op.walk()
            if child is not op
            for v in child.operands
            if v in names and v not in seen
        )
        operands[op] = [*explicit, *captured]
        for port, value in enumerate(operands[op]):
            users[value].append((port, op))
        op_hash[op] = _shape(op, operands[op])
    before = {v: digest(("arg", str(v.type))) for v in block.args}
    for i, op in enumerate(ops):
        producer = digest((op_hash[op], [] if i in sites else [before[v] for v in operands[op]]))
        for j, v in enumerate(op.results):
            before[v] = digest((producer, j))
    after = {}

    def uses(value):
        return digest(sorted((port, after[op]) for port, op in users[value]))

    for i in reversed(range(len(ops))):
        op = ops[i]
        after[op] = digest((op_hash[op], [] if i in sites else [uses(v) for v in op.results]))
    suffix = {v: uses(v) for v in names}

    def boundary(indices):
        members = {ops[i] for i in indices}
        inputs = dict.fromkeys(v for i in indices for v in operands[ops[i]] if v.owner not in members)
        outputs = [
            v for i in indices for v in ops[i].results if any(user not in members for _, user in users[v])
        ]
        return list(inputs), outputs

    def context(indices):
        inputs, outputs = boundary(indices)
        slots = {v: ("input", j) for j, v in enumerate(inputs)}
        body = []
        for row, i in enumerate(indices):
            op = ops[i]
            body.append((op_hash[op], [slots[v] for v in operands[op]]))
            slots.update((v, ("result", row, j)) for j, v in enumerate(op.results))
        return digest(
            {
                "inputs": [(str(v.type), before[v], suffix[v]) for v in inputs],
                "body": body,
                "outputs": [(slots[v], str(v.type), suffix[v]) for v in outputs],
            }
        )

    envelopes = {
        i: sorted({i} | {j for rs in menus[i].values() for r in rs for j in r["ops"]}) for i in sites
    }
    comparisons = {}
    rows = []

    def add(roots, unit, variant, region):
        covered = region["ops"] if region is not None else list(roots)
        if roots not in comparisons:
            span = sorted({j for i in roots for j in envelopes[i]})
            comparisons[roots] = (span, context(span))
        envelope, comparison = comparisons[roots]
        ins, outs = boundary(covered)
        signature = {
            "comparison": comparison,
            "unit": unit,
            "design": units.get(unit),
            "input_types": [str(v.type) for v in ins],
            "output_types": [str(v.type) for v in outs],
        }
        if region is not None:
            signature.update(
                {k: region[k] for k in ("mapping", "exit", "tile_storage", "fields") if k in region}
            )
            signature["parameters"] = {
                k: True if k == "bias_argument" else v for k, v in region["parameters"].items()
            }
            signature["members"] = [envelope.index(i) for i in covered]
        family = digest(signature)
        rows.append(
            {
                "id": digest((roots, unit, variant, family)),
                "family": family,
                "comparison": comparison,
                "sites": [sites[i].site for i in roots],
                "ops": list(covered),
                "unit": unit,
                "variant": variant,
                "region": region,
                "inputs": [names[v] for v in ins],
                "outputs": [names[v] for v in outs],
                "signature": signature,
            }
        )

    for i in sites:
        add((i,), "host", None, None)
        for unit, options in menus[i].items():
            for variant, region in enumerate(options):
                add((i,), unit, variant, region)
    for unit, region in pairs:
        add(tuple(region["ops"]), unit, None, region)
    return rows
