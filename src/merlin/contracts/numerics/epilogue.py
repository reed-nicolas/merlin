"""Declarations for typed producer exits and their source families."""

from collections.abc import Mapping


FLOAT_STEPS = (["multiply_pow2_rne"], ["multiply_pow2_rne", "add_bias_trunc"])


def _positions(value):
    return isinstance(value, list) and bool(value) and all(type(i) is int and i >= 0 for i in value) and len(set(value)) == len(value)


def _strings(value):
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def _properties(value):
    return isinstance(value, dict) and all(isinstance(key, str) and isinstance(item, str)
                                           for key, item in value.items())


def _stage_types(body):
    """Validate one flat scalar body in operation_shape's canonical form."""
    if not isinstance(body, list) or len(body) != 1:
        return None
    block = body[0]
    if not isinstance(block, (list, tuple)) or len(block) != 2:
        return None
    args, nodes = block
    if not _strings(args) or len(args) < 2 or not isinstance(nodes, list) or not nodes:
        return None
    inputs = {("arg", len(args), i): typ for i, typ in enumerate(args[:-1])}
    values = inputs.copy()
    used = set()
    for index, node in enumerate(nodes):
        if not isinstance(node, (list, tuple)) or len(node) != 6:
            return None
        op, props, attrs, operands, results, nested = node
        if (not isinstance(op, str) or "." not in op or not _properties(props)
                or not _properties(attrs) or any(key.startswith("prov.") for key in attrs)
                or not isinstance(operands, list) or not _strings(results) or nested != []):
            return None
        for operand in operands:
            if not isinstance(operand, (list, tuple)) or len(operand) != 2:
                return None
            ref, typ = operand
            if (not isinstance(ref, (list, tuple)) or len(ref) not in (3, 4)
                    or not isinstance(ref[0], str) or any(type(i) is not int for i in ref[1:])
                    or not isinstance(typ, str) or values.get(tuple(ref)) != typ):
                return None
            used.add(tuple(ref))
        if index == len(nodes) - 1:
            if op == "linalg.yield" and not results and len(operands) == 1 and operands[0][1] == args[-1]:
                if inputs.keys() <= used:
                    return args
            return None
        if op == "linalg.yield" or not results:
            return None
        values.update((("res", len(args), index, i), typ) for i, typ in enumerate(results))


def _known_format(key, formats):
    return isinstance(key, str) and key in formats


def validate_families(families, formats):
    if not isinstance(families, Mapping):
        raise ValueError("expected an epilogue family table")
    for name, row in families.items():
        if (not isinstance(name, str) or not name or not isinstance(row, Mapping)
                or set(row) != {"source", "stages", "flow", "sides"}
                or not isinstance(row["source"], str) or not row["source"]
                or not isinstance(row["stages"], list) or not row["stages"]
                or not isinstance(row["flow"], Mapping)):
            raise ValueError(f"{name}: invalid epilogue family")
        flow, sides = row["flow"], row["sides"]
        if (set(flow) != {"inputs", "input_format", "output_format"}
                or not _positions(flow["inputs"])
                or any(not _known_format(flow[k], formats) for k in ("input_format", "output_format"))
                or not isinstance(sides, Mapping) or set(sides) != set(map(str, flow["inputs"]))):
            raise ValueError(f"{name}: invalid epilogue flow")
        for index, ports in sides.items():
            if (not isinstance(ports, Mapping) or index in ports
                    or set(ports) | {index} != set(map(str, range(len(ports) + 1)))):
                raise ValueError(f"{name}: invalid epilogue side inputs")
            for port in ports.values():
                if (not isinstance(port, Mapping) or set(port) != {"format", "projections"}
                        or not _known_format(port["format"], formats) or not isinstance(port["projections"], list)
                        or not port["projections"]
                        or any(p not in ("identity", "feature") for p in port["projections"])):
                    raise ValueError(f"{name}: invalid epilogue side input")
        for stage, body in enumerate(row["stages"]):
            args = _stage_types(body)
            if args is None:
                raise ValueError(f"{name}: invalid canonical epilogue stage {stage}")
            for index, ports in (sides.items() if stage == 0 else (("0", {}),)):
                input_formats = {**{key: port["format"] for key, port in ports.items()},
                                 index: flow["input_format"]}
                expected = [input_formats[str(i)] for i in range(len(input_formats))] + [flow["output_format"]]
                if len(args) != len(expected) or any(
                    formats[key]["name"] != f"{typ}.raw" for typ, key in zip(args, expected, strict=True)
                ) or (stage and flow["input_format"] != flow["output_format"]):
                    raise ValueError(f"{name}: invalid epilogue stage {stage} ports")


def validate_float_binding(name, binding, path, mapping, reduction, formats, families):
    output = path["output"]
    fmt = formats[output]
    bias = path["steps"] == FLOAT_STEPS[1]
    roles = {"scale", "bias"} if bias else {"scale"}
    if (output != reduction["result"] or mapping.get("result", {}).get("readout") !=
            {"dtype": fmt["name"], "bits": fmt["bits"]}
            or not isinstance(binding, Mapping) or set(binding) != roles | {"epilogue"}
            or any(binding[k] != {"storage": "tile", "format": output} for k in roles)):
        raise ValueError(f"{name}: invalid floating readout binding")
    epilogue = binding["epilogue"]
    if not isinstance(epilogue, Mapping) or set(epilogue) != {"producers", "families"}:
        raise ValueError(f"{name}: invalid epilogue binding")
    producers, admitted = epilogue["producers"], epilogue["families"]
    if (not isinstance(producers, Mapping) or not producers
            or not isinstance(admitted, list) or not admitted
            or any(not isinstance(key, str) or key not in families for key in admitted)
            or len(admitted) != len(set(admitted))):
        raise ValueError(f"{name}: invalid epilogue producers or family IDs")
    if any(families[key]["flow"]["input_format"] != output for key in admitted):
        raise ValueError(f"{name}: epilogue flow must match the readout format")
    for op, row in producers.items():
        if (not isinstance(op, str) or "." not in op or not isinstance(row, Mapping)
                or set(row) != {"result", "operands", "bias_operand", "feature_axis"}
                or any(type(row[k]) is not int for k in ("result", "operands", "feature_axis"))
                or row["result"] != 0 or row["operands"] < 1
                or (row["bias_operand"] is not None
                    and (not bias or type(row["bias_operand"]) is not int
                         or row["bias_operand"] != row["operands"]))):
            raise ValueError(f"{name}: invalid epilogue producer {op}")
