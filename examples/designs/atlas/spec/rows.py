"""Atlas BF16 row programs. Intermediates are raw words, including broadcast scalars."""

from .config import AtlasConfig

# A row reduction's second operand pads the last partial register pair.
_INVERSE_STD = [
    ["total", "VREDSUM_ROW_BF16", "squares", 0],
    ["variance", "VMUL_BF16", "total", "inv_n"],
    ["adjusted", "VADD_BF16", "variance", "epsilon"],
    ["root", "VSQRT", "adjusted"],
    ["scale", "VRECIP_BF16", "root"],
]

_EXP_FLOOR = 0xc300  # -128

_SIGMOID = [
    ["negative", "VSUB_BF16", 0, "x"],
    ["clamped", "VMAX_BF16", "negative", _EXP_FLOOR],
    ["exp", "VEXP", "clamped"],
    ["denominator", "VADD_BF16", 0x3f80, "exp"],
    ["gate", "VRECIP_BF16", "denominator"],
]

PROGRAMS = {
    "phase": {"inputs": ["x", "frequencies"], "stages": [["angle", "VMUL_BF16", "x", "frequencies"]]},
    "sigmoid": {"inputs": ["x"], "stages": _SIGMOID},
    "silu": {
        "inputs": ["x"],
        "stages": [*_SIGMOID, ["out", "VMUL_BF16", "x", "gate"]],
    },
    "gelu_tanh": {
        "inputs": ["x"],
        "stages": [
            ["square", "VMUL_BF16", "x", "x"],
            ["cube", "VMUL_BF16", "square", "x"],
            ["cubic", "VMUL_BF16", "cube", 0x3d37],  # 0.044715
            ["sum", "VADD_BF16", "x", "cubic"],
            ["scaled", "VMUL_BF16", "sum", 0x3f4c],  # sqrt(2/pi)
            ["tanh", "VTANH", "scaled"],
            ["shifted", "VADD_BF16", "tanh", 0x3f80],
            ["gate", "VMUL_BF16", "shifted", 0x3f00],
            ["out", "VMUL_BF16", "x", "gate"],
        ],
    },
    "residual_add": {
        "inputs": ["x", "residual"],
        "stages": [["out", "VADD_BF16", "x", "residual"]],
    },
    "rms_norm": {
        "inputs": ["x", "inv_n", "epsilon"],
        "stages": [
            ["squares", "VSQUARE_BF16", "x"],
            *_INVERSE_STD,
            ["out", "VMUL_BF16", "x", "scale"],
        ],
    },
    "layer_norm": {
        "inputs": ["x", "inv_n", "epsilon"],
        "stages": [
            ["sum", "VREDSUM_ROW_BF16", "x", 0],
            ["mean", "VMUL_BF16", "sum", "inv_n"],
            ["centered", "VSUB_BF16", "x", "mean"],
            ["squares", "VMUL_BF16", "centered", "centered"],
            *_INVERSE_STD,
            ["out", "VMUL_BF16", "centered", "scale"],
        ],
    },
    # VEXP can wrap for large negative inputs, including additive mask values.
    "softmax": {
        "inputs": ["x"],
        "stages": [
            ["peak", "VREDMAX_ROW_BF16", "x", 0xff80],
            ["shifted", "VSUB_BF16", "x", "peak"],
            ["clamped", "VMAX_BF16", "shifted", _EXP_FLOOR],
            ["exp", "VEXP", "clamped"],
            ["sum", "VREDSUM_ROW_BF16", "exp", 0],
            ["scale", "VRECIP_BF16", "sum"],
            ["out", "VMUL_BF16", "exp", "scale"],
        ],
    },
}


def _wide(x):
    import numpy as np

    return (np.asarray(x, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def _bits(x, *, truncate=False):
    import numpy as np

    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    if not truncate:
        bits = bits + np.uint32(0x7fff) + ((bits >> 16) & 1)
    return np.where(np.isnan(x), 0x7fc0, bits >> 16).astype(np.uint16)


def _key(x):
    import numpy as np

    return np.where(x & 0x8000, ~x, x ^ 0x8000)


def _reduce(x, pad, width, *, maximum):
    import numpy as np

    while x.shape[-1] > 1:
        tail = -x.shape[-1] % width
        if tail:
            x = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, tail)], constant_values=pad)
        groups = x.reshape(*x.shape[:-1], -1, width)
        if maximum:
            key = _key(groups).max(axis=-1)
            x = np.where(key & 0x8000, key ^ 0x8000, ~key)
        else:
            total = _wide(groups)
            while total.shape[-1] > 1:
                total = total[..., ::2] + total[..., 1::2]
            x = _bits(total[..., 0])
    return x


def _operand(name, value):
    import numpy as np

    if name == "epsilon":
        if type(value) is not float or not np.isfinite(value) or value < 0:
            raise ValueError("expected a finite nonnegative normalization epsilon")
        return _bits(value)
    if (not isinstance(value, np.ndarray) or value.dtype not in (np.float32, np.uint16)
            or not value.ndim or not value.size):
        raise ValueError("expected nonempty FP32 or BF16 rows")
    return _bits(value) if value.dtype == np.float32 else value


def _lookup(op, words):
    import numpy as np

    from merlin.contracts.numerics.elementwise import reference_table
    from .nums import ELEMENTWISE

    return np.frombuffer(reference_table(ELEMENTWISE[op]), dtype="<u2")[words]


def evaluate(program, data, **operands):
    """Execute a row program or unary table on CPU FP32 or raw BF16 rows."""
    import numpy as np

    from .isa import atlas
    from .nums import TABLES

    if program in TABLES:
        if operands:
            raise ValueError(f"{program} expects one input")
        return _lookup(program, _operand("x", data))
    spec = PROGRAMS[program]
    first, *rest = spec["inputs"]
    expected = set(rest) - {"inv_n"}
    if operands.keys() != expected:
        raise ValueError(f"{program} expects inputs {[first, *sorted(expected)]}")
    operands[first] = data
    values = {name: _operand(name, value) for name, value in operands.items()}
    if "inv_n" in rest:
        values["inv_n"] = _bits(1.0 / data.shape[-1])
    width = AtlasConfig().tile
    with np.errstate(invalid="ignore", over="ignore"):
        for name, instruction, *inputs in spec["stages"]:
            op = atlas.vector_operations[instruction]
            a, *rhs = [values[v] if isinstance(v, str) else np.uint16(v) for v in inputs]
            if op in ("row_sum", "row_max"):
                value = _reduce(a, rhs[0], width, maximum=op == "row_max")
            elif op == "maximum":
                value = np.where(_key(a) > _key(rhs[0]), a, rhs[0])
            elif op in ("add", "sub", "mul"):
                fn = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op]
                value = _bits(fn(_wide(a), _wide(rhs[0])), truncate=op != "mul")
            else:
                value = _lookup(op, a)
            values[name] = value
    return value
