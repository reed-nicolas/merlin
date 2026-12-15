"""Evaluate closed parts of an exported graph before collecting placement candidates."""

from .weights import STORED


def fold_stored(program, proved, mutable, *, operations, endpoint, read, evaluate, lift):
    """Extend proved constants to admitted endpoints, retaining all external uses.

    The importer supplies pure operations, exact row semantics and its binding
    format. A declined row returns None. No example inputs participate.
    """
    nodes = tuple(program.graph.nodes)
    signature = program.graph_signature
    stored = {spec.arg.name: spec.target for spec in signature.input_specs
              if spec.kind.name.lower().removesuffix("_tensor") in STORED}
    if signature.buffers_to_mutate or any(n.op == "placeholder" and n in mutable for n in nodes):
        stored.clear()

    if any(n.op != "call_function" or n in mutable for n in proved):
        raise ValueError("constant seeds must be immutable computed values")
    available = set(proved)
    for node in nodes:
        if node in mutable:
            continue
        if node.op == "placeholder" and node.name in stored:
            available.add(node)
        elif (node.op == "call_function" and str(node.target) in operations
              and available.issuperset(node.all_input_nodes)):
            available.add(node)

    needed = set()
    for node in reversed(nodes):
        if node in available and node not in proved and node.op == "call_function":
            if node in needed or endpoint(node):
                needed.add(node)
                needed.update(node.all_input_nodes)

    values = dict(proved)
    for node in nodes:
        if node not in needed or node in values:
            continue
        if node.op == "placeholder":
            key = stored[node.name]
            state = program.state_dict if key in program.state_dict else program.constants
            value = read(node, state[key])
        elif all(arg in values for arg in node.all_input_nodes):
            value = evaluate(node, values)
        else:
            continue
        if value is not None:
            values[node] = value

    selected = set()
    for node in reversed(nodes):
        if node not in values or node in proved or node.op != "call_function":
            continue
        if endpoint(node) or any(user in selected for user in node.users):
            selected.add(node)
    if not selected:
        return {}
    rows = {node: values[node] for node in nodes if node in selected}
    roots = {arg: values[arg] for node in rows for arg in node.all_input_nodes if arg.op == "placeholder"}
    return lift(rows, roots)
