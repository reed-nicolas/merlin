"""Portable typed tile operations with explicit rounding and scale conventions."""

PACK = "bf16_to_e4m3_rne_flush_saturate_i32_exponent"
PRODUCT = "bf16_scale_pow2_add_bias_truncate"
CLAMP = "bf16_clamp_sign_bit"
FEATURE_MUL = "bf16_last_axis_mul_rne"


def signature(design, mapping, operands=None):
    row = design.software["tile_operations"][mapping]
    if not isinstance(row, dict):
        raise ValueError("invalid tile operation")
    engine = design.numerics["tile_functions"].get(row.get("function"))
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
    if engine == CLAMP and set(row) == fields:
        return [bf], [bf], False
    if engine == PRODUCT and set(row) == fields | {"product"}:
        product = design.software["mappings"].get(row["product"], {})
        if product.get("tile") == [m, n, n] and product["transpose_weights"]:
            return [codes, "tensor<i32>", f"tensor<{n}x{n}xi8>", f"tensor<{n}x1xi32>", f"tensor<{n}xbf16>"], [bf], False
    raise ValueError(f"unsupported tile function or geometry for {mapping}")


def evaluate(design, mapping, arrays, exponent):
    import numpy as np
    from merlin.contracts.dialects.virtual import evaluate_virtual_tile

    row = design.software["tile_operations"][mapping]
    engine = design.numerics["tile_functions"][row["function"]]
    x = arrays[0]
    if engine == FEATURE_MUL:
        return [(x.astype(np.float32) * arrays[1].astype(np.float32)).astype(x.dtype)]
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
    if engine != PRODUCT:
        raise ValueError("unsupported tile arithmetic")
    _, sx, w, sw, bias = arrays
    sums = sx.astype(np.int64) + sw[:, 0]
    if np.any((sums < -100) | (sums > 95)) or np.any((bias.view(np.uint16) & 0x7fff) >= 0x7b00):
        raise ValueError("power-of-two readout outside the finite normal scale domain")
    raw = evaluate_virtual_tile(design, row["product"], x.tobytes(), w.tobytes())
    words = np.frombuffer(raw, dtype=bias.dtype).reshape(row["tile"])
    restored = np.ldexp(words.astype(np.float32), sums).astype(bias.dtype)
    total = restored.astype(np.float32) + bias.astype(np.float32)
    if not np.isfinite(total).all():
        raise ValueError("nonfinite scaled readout")
    return [(total.view(np.uint32) >> 16).astype(np.uint16).view(bias.dtype)]
