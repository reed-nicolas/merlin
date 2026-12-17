"""Discover target-declared SSA patterns at their exit."""


def match_pattern(root, pattern):
    """Match (result, operation, operands) rows in reverse topological order.

    Repeated names bind the same SSA value. Undeclared operands are inputs.
    """
    if not pattern or root.name != pattern[-1][1] or len(root.results) != 1:
        return None
    values = {pattern[-1][0]: root.results[0]}
    ops = {}
    for name, kind, inputs in reversed(pattern):
        if name not in values or name in ops:
            return None
        op = values[name].owner
        if (getattr(op, "name", None) != kind or op.parent is not root.parent
                or len(op.results) != 1 or len(op.operands) != len(inputs)):
            return None
        ops[name] = op
        for port, operand in zip(inputs, op.operands, strict=True):
            if values.setdefault(port, operand) is not operand:
                return None
    members = set(ops.values())
    if len(members) != len(ops) or any(value.owner in members for k, value in values.items() if k not in ops):
        return None
    return ops
