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

PROGRAMS = {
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
            ["clamped", "VMAX_BF16", "shifted", 0xc300],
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


def evaluate(program, data, *, epsilon=None):
    """Execute the declared stages on CPU FP32 or raw BF16 rows."""
    import numpy as np

    from merlin.contracts.numerics.elementwise import reference_table
    from .isa import atlas
    from .nums import ELEMENTWISE

    if data.dtype not in (np.float32, np.uint16) or not data.ndim or not data.shape[-1]:
        raise ValueError("expected nonempty FP32 or BF16 rows")
    values = {"x": _bits(data) if data.dtype == np.float32 else data}
    if program in ("layer_norm", "rms_norm"):
        if type(epsilon) is not float or not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("expected a finite nonnegative normalization epsilon")
        values.update(epsilon=_bits(epsilon), inv_n=_bits(1.0 / data.shape[-1]))
    width = AtlasConfig().tile
    with np.errstate(invalid="ignore", over="ignore"):
        for name, instruction, *inputs in PROGRAMS[program]["stages"]:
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
                table = reference_table(ELEMENTWISE[op])
                value = np.frombuffer(table, dtype="<u2")[a]
            values[name] = value
    return value
