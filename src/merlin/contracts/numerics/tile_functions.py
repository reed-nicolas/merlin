"""Portable typed tile operations with explicit rounding and scale conventions."""

from hashlib import sha256
import re

PACK = "bf16_to_e4m3_rne_flush_saturate_i32_exponent"
PRODUCT = "bf16_scale_pow2_add_bias_truncate"
CLAMP = "bf16_clamp_sign_bit"
MUL = "bf16_mul_rne"
BROADCAST_MUL = "bf16_broadcast_last_mul_rne"
BROADCAST_ADD = "bf16_broadcast_last_add_truncate"
FEATURE_MUL = "bf16_last_axis_mul_rne"


def readout_domain(design, mapping):
    row = design.software["tile_operations"][mapping]
    function = design.numerics["tile_functions"][row["function"]]
    bounds = function.get("exponent_sums")
    limit = function.get("bias_magnitude_limit")
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(v) is not int for v in bounds)
            or not -126 <= bounds[0] <= bounds[1] <= 127 or type(limit) is not int or not 0 < limit <= 0x7f80):
        raise ValueError("invalid scaled product domain")
    return *bounds, limit


def signature(design, mapping, operands=None):
    row = design.software["tile_operations"][mapping]
    if not isinstance(row, dict):
        raise ValueError("invalid tile operation")
    engine = design.numerics["tile_functions"].get(row.get("function"))
    if engine in (BROADCAST_MUL, BROADCAST_ADD) and set(row) == {"function", "instructions"}:
        if operands is None:
            return
        if len(operands) != 2 or not all(hasattr(v.type, "get_shape") for v in operands):
            raise ValueError("last-axis broadcast requires two tensors")
        shapes = [v.type.get_shape() for v in operands]
        for i, shape in enumerate(shapes):
            feature = (1,) * (len(shape) - 1) + shape[-1:]
            if len(shape) >= 2 and min(shape) > 0 and shape != feature and shapes[1 - i] == feature:
                inputs = [f"tensor<{'x'.join(map(str, dims))}xbf16>" for dims in shapes]
                return inputs, [inputs[i]], False
        raise ValueError("last-axis broadcast requires a singleton feature tensor")
    if engine == FEATURE_MUL and set(row) == {"function", "instructions"}:
        if operands is None:
            return
        if len(operands) != 2 or not all(hasattr(v.type, "get_shape") for v in operands):
            raise ValueError("feature product requires two tensors")
        first = len(operands[0].type.get_shape()) == 1
        shape = operands[1 if first else 0].type.get_shape()
        if len(shape) < 2 or min(shape) <= 0:
            raise ValueError("feature product requires static rows")
        bf = f"tensor<{'x'.join(map(str, shape))}xbf16>"
        inputs = [bf, f"tensor<{shape[-1]}xbf16>"]
        return inputs[::-1] if first else inputs, [bf], False
    if not isinstance(row.get("tile"), list) or len(row["tile"]) != 2:
        raise ValueError("a tile operation requires two extents")
    m, n = row["tile"]
    if any(type(d) is not int or d <= 0 for d in (m, n)):
        raise ValueError("tile extents must be positive integers")
    bf = f"tensor<{m}x{n}xbf16>"
    codes = f"tensor<{m}x{n}xi8>"
    fields = {"function", "tile", "instructions"}
    if engine == PACK and set(row) == fields:
        return [bf], [codes, "tensor<i32>"], True
    if isinstance(engine, dict) and engine.get("algorithm") == "bf16_lookup" and set(row) == fields:
        if (set(engine) != {"algorithm", "sha256"} or not isinstance(engine["sha256"], str)
                or not re.fullmatch("[0-9a-f]{64}", engine["sha256"])):
            raise ValueError("invalid BF16 lookup digest")
        return [bf], [bf], False
    if engine == MUL and set(row) == fields:
        return [bf, bf], [bf], False
    if engine == CLAMP and set(row) == fields:
        return [bf], [bf], False
    if isinstance(engine, dict) and engine.get("algorithm") == PRODUCT and set(row) == fields | {"product"}:
        readout_domain(design, mapping)
        product = design.software["mappings"][row["product"]]
        rows, columns, k = product["tile"]
        if rows == m and not n % columns and product["transpose_weights"]:
            return [f"tensor<{m}x{k}xi8>", "tensor<i32>", f"tensor<{n}x{k}xi8>",
                    f"tensor<{n}x1xi32>", f"tensor<{n}xbf16>"], [bf], False
    raise ValueError(f"unsupported tile function or geometry for {mapping}")


def evaluate(design, mapping, arrays, exponent, *, tables=None):
    import numpy as np
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile

    row = design.software["tile_operations"][mapping]
    engine = design.numerics["tile_functions"][row["function"]]
    x = arrays[0]
    if engine in (BROADCAST_MUL, BROADCAST_ADD):
        left, right = (a.astype(np.float32) for a in arrays)
        with np.errstate(invalid="ignore", over="ignore"):
            result = left * right if engine == BROADCAST_MUL else left + right
        words = result.view(np.uint32)
        if engine == BROADCAST_MUL:
            words = words + np.uint32(0x7fff) + ((words >> 16) & 1)
        return [np.where(np.isnan(result), 0x7fc0, words >> 16).astype(np.uint16).view(x.dtype)]
    if engine in (FEATURE_MUL, MUL):
        return [(x.astype(np.float32) * arrays[1].astype(np.float32)).astype(x.dtype)]
    if isinstance(engine, dict) and engine.get("algorithm") == "bf16_lookup":
        raw = (tables or {}).get(row["function"], b"")
        if len(raw) != 2 * 65536 or sha256(raw).hexdigest() != engine["sha256"]:
            raise ValueError(f"missing or incorrect numerical table for {row['function']}")
        words = np.frombuffer(raw, dtype="<u2")[x.view(np.uint16)]
        return [words.astype(np.uint16, copy=False).view(x.dtype)]
    if engine == CLAMP:
        return [(x.view(np.uint16) * ((x.view(np.uint16) >> 15) == 0)).view(x.dtype)]
    if engine == PACK:
        if not -127 <= exponent <= 127:
            raise ValueError("static exponent outside signed scale domain")
        words = x.view(np.uint16)
        flush = ((words & 0x7f80) == 0) | ((words & 0x7fff) > 0x7f80)
        normal = np.where(flush, np.uint16(0), words).view(x.dtype)
        scaled = np.ldexp(normal.astype(np.float64), -exponent)
        magnitude = np.minimum(np.abs(scaled), 448)
        fraction, power = np.frexp(magnitude)
        rounded = np.ldexp(np.rint(fraction * 16), power - 4)
        fraction, power = np.frexp(rounded)
        bits = ((power + 6) << 3) + (fraction * 16 - 8).astype(np.int32)
        codes = np.where(rounded < 2**-6, 0, bits | (np.signbit(scaled).astype(np.int32) << 7))
        return [codes.astype(np.int8), np.asarray(exponent, dtype=np.int32)]
    if not isinstance(engine, dict) or engine.get("algorithm") != PRODUCT:
        raise ValueError("unsupported tile arithmetic")
    _, sx, w, sw, bias = arrays
    sums = sx.astype(np.int64) + sw[:, 0]
    minimum, maximum, limit = readout_domain(design, mapping)
    if np.any((sums < minimum) | (sums > maximum)) or np.any((bias.view(np.uint16) & 0x7fff) >= limit):
        raise ValueError("power-of-two readout outside the finite normal scale domain")
    rows, columns, _ = design.software["mappings"][row["product"]]["tile"]
    panels = []
    for start in range(0, len(w), columns):
        raw = evaluate_virtual_tile(design, row["product"], x.tobytes(), w[start:start + columns].tobytes())
        panels.append(np.frombuffer(raw, dtype=bias.dtype).reshape(rows, columns))
    words = np.concatenate(panels, axis=1)
    restored = np.ldexp(words.astype(np.float32), sums).astype(bias.dtype)
    total = restored.astype(np.float32) + bias.astype(np.float32)
    if not np.isfinite(total).all():
        raise ValueError("nonfinite scaled readout")
    return [(total.view(np.uint32) >> 16).astype(np.uint16).view(bias.dtype)]
