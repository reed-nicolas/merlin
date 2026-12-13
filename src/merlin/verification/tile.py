"""Execute contract-bound tiles in the independent interface reference."""

import copy
import hashlib
from collections.abc import Mapping
from functools import partial
from math import prod

import numpy as np

from merlin.contracts.dialects.virtual import evaluate_virtual_tile, virtual_tile_signatures
from merlin.verification.reference import ReferenceError, storage_dtype


def evaluator(designs, tables=None):
    """Bind evaluators only for mappings with executable numerical semantics.

    ``tables`` maps ``(unit, mapping)`` to the result words of a table-defined map,
    as supplied by its out-of-tree recipe; each is refused unless its digest is the declared one.
    """
    designs = {design.name: design for design in designs}
    signatures = {name: virtual_tile_signatures(design) for name, design in designs.items()}
    tables = dict(tables or {})
    for (unit, mapping), words in tables.items():
        if unit not in designs or not designs[unit].is_map(mapping):
            raise ReferenceError(f"a table is bound to {unit}.{mapping}, which is not a selected map")
        try:
            map_engine(designs[unit], mapping).check_table(words)
        except ValueError as error:
            raise ReferenceError(str(error)) from error
    return partial(_evaluate, designs, signatures, tables)


def _evaluate(designs, signatures, tables, op, env):
    name = op.op_name.data if op.name == "builtin.unregistered" else op.name
    if name not in ("m2m_contract.tile", "m2m_contract.quantize", "m2m_contract.map", "m2m_contract.scaled_tile",
                    "merlin_iface.tile", "merlin_iface.scaled_tile"):
        return None
    unit, mapping = (op.attributes[name].data for name in ("unit", "mapping"))
    design = designs.get(unit)
    if design is None:
        raise ReferenceError(f"no selected design for tile unit {unit}")
    if op.attributes["design_sha256"].data != design.sha256:
        raise ReferenceError(f"{unit}.{mapping} has a different selected design")
    if design.is_map(mapping):
        return _evaluate_map(design, unit, mapping, tables.get((unit, mapping)), op, env)
    if name.endswith("scaled_tile"):
        return _evaluate_scaled(design, unit, mapping, op, env)
    signature = signatures[unit].get(mapping)
    if signature is None or len(op.operands) not in ((2, 3) if signature.seeded else (2,)) or len(op.results) != 1:
        raise ReferenceError(f"{unit}.{mapping} has no executable reference for this tile form")

    def operand(value):
        array = np.asarray(env[id(value)])
        dtype = np.dtype(storage_dtype(str(value.type.element_type))).newbyteorder("<")
        if array.dtype != dtype or array.shape != value.type.get_shape():
            raise ReferenceError(f"{unit}.{mapping} operand differs from its declared tensor type")
        return array.tobytes()

    types = [value.type for value in (*op.operands, *op.results)]
    shapes = [*signature.shapes, *([signature.shapes[-1]] if len(op.operands) == 3 else [])]
    if ([type_.get_shape() for type_ in types] != shapes
            or [str(type_.element_type) for type_ in types] != [signature.element] * 2 + [signature.result] * (len(types) - 2)):
        raise ReferenceError(f"{unit}.{mapping} differs from the numerical reference ABI")
    output = evaluate_virtual_tile(design, mapping, *(operand(value) for value in op.operands))
    result_type = op.results[0].type
    dtype = np.dtype(storage_dtype(str(result_type.element_type))).newbyteorder("<")
    return [np.frombuffer(output, dtype=dtype).reshape(result_type.get_shape())]


def exact_words(actual, expected):
    """Compare stored scalar bits, including the sign of zero."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    return actual.shape == expected.shape and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()


def _evaluate_map(design, unit, mapping, table, op, env):
    try:
        engine = map_engine(design, mapping).configured(_configuration(op))
    except ValueError as error:
        raise ReferenceError(str(error)) from error
    inputs, results = engine.shapes
    abi = [(tuple(shape), _element(fmt)) for shape, fmt in zip((*inputs, *results), (*engine.inputs, *engine.results), strict=True)]
    if [(tuple(v.type.get_shape()), str(v.type.element_type)) for v in (*op.operands, *op.results)] != abi:
        raise ReferenceError(f"{unit}.{mapping} differs from the numerical reference ABI")
    arrays = []
    for value in op.operands:
        array = np.asarray(env[id(value)])
        dtype = np.dtype(storage_dtype(str(value.type.element_type))).newbyteorder("<")
        if array.dtype != dtype or array.shape != value.type.get_shape():
            raise ReferenceError(f"{unit}.{mapping} operand differs from its declared tensor type")
        arrays.append(array)
    try:
        words = engine.evaluate(arrays, table)
    except ValueError as error:
        raise ReferenceError(str(error)) from error
    outputs = []
    for value, word in zip(op.results, words, strict=True):
        dtype = np.dtype(storage_dtype(str(value.type.element_type))).newbyteorder("<")
        outputs.append(np.ascontiguousarray(word).view(dtype).reshape(value.type.get_shape()))
    return outputs


_ELEMENTS = {("floating", "bf16.raw", 16): "bf16", ("floating", "fp8.e4m3.raw", 8): "f8E4M3FN"}


def _element(fmt):
    """The element type a declared numerical format is stored as."""
    if fmt["kind"] in ("signed_integer", "unsigned_integer"):
        return ("i" if fmt["kind"] == "signed_integer" else "ui") + str(fmt["bits"])
    return _ELEMENTS.get((fmt["kind"], fmt.get("name"), fmt["bits"]))


def _configuration(op):
    value = op.attributes.get("configuration")
    entries = getattr(value, "data", {}) if value is not None else {}
    if value is not None and not isinstance(entries, Mapping):
        raise ReferenceError("a tile configuration is a dictionary")
    result = {}
    for key, entry in entries.items():
        data = getattr(entry, "value", entry)
        result[key] = getattr(data, "data", None)
        if type(result[key]) not in (int, str):
            raise ReferenceError("a tile configuration holds integers and strings")
    return result


def _evaluate_scaled(design, unit, mapping, op, env):
    if str(op.results[0].type.element_type) != "bf16":
        raise ReferenceError(f"{unit}.{mapping} scaled tile restores only a BF16 readout")
    arrays = []
    for value in op.operands:
        array = np.asarray(env[id(value)])
        dtype = np.dtype(storage_dtype(str(value.type.element_type))).newbyteorder("<")
        if array.dtype != dtype or array.shape != value.type.get_shape():
            raise ReferenceError(f"{unit}.{mapping} operand differs from its declared tensor type")
        arrays.append(array)
    result = scaled_tile(design, mapping, *arrays).reshape(op.results[0].type.get_shape())
    dtype = np.dtype(storage_dtype(str(op.results[0].type.element_type))).newbyteorder("<")
    return [result.view(dtype)]


def scaled_tile(design, mapping, lhs, lhs_scale, rhs, rhs_scale, *bias):
    """The tile's BF16 readout words restored by 2**(lhs exponent + rhs row exponent), then the bias added in
    binary32 and rounded to BF16 by the declared ``bias_add`` rule."""
    unit, scale = design.name, design.reduction_policy(mapping)["scale"]
    words = np.frombuffer(evaluate_virtual_tile(design, mapping, lhs.tobytes(), rhs.tobytes()), "<u2")
    words = words.reshape(len(lhs), -1)
    exponents = [_exponents(scale, side, array) for side, array in (("lhs", lhs_scale), ("rhs", rhs_scale))]
    total = exponents[0].reshape(-1, 1) + exponents[1].reshape(1, -1)
    low, high = scale["sum"]
    if not ((low <= total) & (total <= high)).all():
        raise ReferenceError(f"{unit}.{mapping} scale exponent sum outside {scale['sum']}")
    _, values = _bf16_values(words)
    restored = np.ldexp(values, np.broadcast_to(total, values.shape))
    magnitude = np.abs(restored)
    if (((words & 0x7F80) == 0x7F80) | (magnitude != 0) & ((magnitude < 2.0 ** -126)
                                                           | (magnitude > float.fromhex("0x1.fep127")))).any():
        raise ReferenceError(f"{unit}.{mapping} restored readout outside finite normal BF16 or zero")
    result = (restored.astype(np.float32).view("<u4") >> 16).astype("<u2")
    if bias:
        rule = scale.get("bias_add")
        if scale.get("bias") != "after_output_cast" or rule not in ("binary32_nearest_even", "binary32_toward_zero"):
            raise ReferenceError(f"{unit}.{mapping} declares no supported bias addition")
        widen = lambda words: (words.astype("<u4") << 16).view(np.float32)  # noqa: E731
        total = widen(result) + widen(bias[0].view("<u2"))
        bits = total.view("<u4").astype(np.uint64)
        half = 0x7FFF + ((bits >> 16) & 1) if rule == "binary32_nearest_even" else 0
        result = np.where(np.isnan(total), 0x7FC0, (bits + half) >> 16).astype("<u2")
    return result


def _exponents(scale, side, array):
    record = scale["operands"][side]
    exponents = array.astype(np.int64)
    if record["codec"] == "E8M0":
        if (exponents == 255).any():
            raise ReferenceError("an E8M0 scale code 255 has no decoded value")
        exponents = exponents - record["bias"]
    elif record["codec"] != "exponent":
        raise ReferenceError(f"unsupported scale codec {record['codec']}")
    low, high = scale["exponent"]
    if not ((low <= exponents) & (exponents <= high)).all():
        raise ReferenceError(f"a scale exponent outside {scale['exponent']}")
    return exponents


def _bf16_values(array):
    """Raw words and exact float64 values of a 16-bit binary floating tile; nonfinite words read as 0."""
    words = np.ascontiguousarray(array).view("<u2")
    finite = np.where((words & 0x7F80) == 0x7F80, 0, words)
    values = (finite.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return words, values


class _MapEngine:
    def __init__(self, design, mapping):
        self.design, self.mapping = design, mapping
        self.row = design.software["mappings"][mapping]
        self.arithmetic = design.map_arithmetic(mapping)
        self.policy = self.arithmetic["policy"]
        formats = design.numerics["formats"]
        self.inputs = [formats[name] for name in self.arithmetic["inputs"]]
        self.results = [formats[name] for name in self.arithmetic["results"]]

    def refuse(self, reason):
        raise ValueError(f"{self.design.name}.{self.mapping}: {reason}")

    def configured(self, configuration):
        """This engine for one call's configuration; most maps leave nothing open."""
        if configuration:
            self.refuse("this map takes no configuration")
        return self

    def check_table(self, words):
        self.refuse("this map is not defined by a table")


class UnaryTable(_MapEngine):
    """``bf16_unary_table`` v1: one 16-bit input tile, one 16-bit result tile, by table lookup.

    The table holds the result word of every input word, in input order, as little-endian
    16-bit words; ``policy.table_sha256`` is the SHA-256 of those 131,072 bytes.
    """

    def __init__(self, design, mapping):
        super().__init__(design, mapping)
        digest = self.policy.get("table_sha256")
        if (len(self.inputs) != 1 or len(self.results) != 1
                or any(f["kind"] != "floating" or f["bits"] != 16 for f in (*self.inputs, *self.results))
                or not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            self.refuse("a unary table map has one 16-bit floating input and result and a table_sha256")
        self.shapes = ([tuple(self.row["tile"])], [tuple(self.row["tile"])])

    def check_table(self, words):
        words = bytes(words)
        if len(words) != 2 * 65536 or hashlib.sha256(words).hexdigest() != self.policy["table_sha256"]:
            self.refuse("table words differ from the declared table_sha256")
        return np.frombuffer(words, dtype="<u2")

    def evaluate(self, arrays, table):
        if table is None:
            self.refuse("a unary table map requires its bound table words")
        (array,) = arrays
        return [self.check_table(table)[np.ascontiguousarray(array).view("<u2")]]


_CODES = {"fp8.e4m3.raw": (4, 3, 7)}  # exponent bits, fraction bits, bias


class ScaledQuantize(_MapEngine):
    """``scaled_fp8_quantize`` v1: one 16-bit floating tile to codes plus one E8M0 scale code per group
    of ``operand_scale.elements`` trailing elements.

    code = floor(log2(peak)) - exponent_shift + bias, where peak is the largest finite magnitude in the
    group, or bias when the peak is 0; codes = round(x / 2**(code - bias)) in the declared code format.
    A group whose peak is nonzero and below minimum_absmax, or whose code is not below nonfinite_code,
    is refused.
    """

    SCALE = {"codec", "elements", "bias", "minimum_absmax", "nonfinite_code", "exponent_shift", "encode", "decode"}

    def __init__(self, design, mapping):
        super().__init__(design, mapping)
        policy = self.policy
        scale = policy.get("operand_scale")
        if (set(policy) != {"model", "operand_scale", "input_scale_direction", "codes"}
                or len(self.inputs) != 1 or len(self.results) != 2
                or self.inputs[0]["kind"] != "floating" or self.inputs[0]["bits"] != 16
                or self.results[1] != {"kind": "unsigned_integer", "bits": 8}
                or policy["input_scale_direction"] != "divide"):
            self.refuse("a scaled quantize map has one 16-bit floating input, codes and an 8-bit scale code per group")
        if (not isinstance(scale, dict) or set(scale) != self.SCALE or scale["codec"] != "E8M0"
                or type(scale["elements"]) is not int or scale["bias"] != 127 or scale["nonfinite_code"] != 255
                or type(scale["exponent_shift"]) is not int
                or type(scale["minimum_absmax"]) is not float or not scale["minimum_absmax"] > 0):
            self.refuse("unsupported operand_scale record")
        self._check_codes()
        tile = tuple(self.row["tile"])
        rank = next((r for r in range(1, len(tile) + 1) if prod(tile[len(tile) - r:]) == scale["elements"]), None)
        if rank is None:
            self.refuse("operand_scale elements are not a trailing block of the tile")
        self.axes = tuple(range(len(tile) - rank, len(tile)))
        self.shapes = ([tile], [tile, tile[:len(tile) - rank] + (1,) * rank])

    def _check_codes(self):
        codes = self.policy.get("codes")
        if (not isinstance(codes, dict)
                or set(codes) != {"format", "rounding", "finite_max", "subnormal", "nan", "infinity"}
                or codes["format"] not in _CODES or codes["format"] != self.results[0].get("name")
                or self.results[0]["bits"] != 1 + sum(_CODES[codes["format"]][:2])
                or (codes["rounding"], codes["subnormal"], codes["nan"], codes["infinity"])
                != ("rne", "flush_to_positive_zero", "positive_zero", "saturate")):
            self.refuse("unsupported codes record")
        self.finite_max = self._encode_magnitude(float(codes["finite_max"]))

    def _encode_magnitude(self, value):
        ebits, mbits, bias = _CODES[self.policy["codes"]["format"]]
        mantissa, exponent = np.frexp(value)
        biased = exponent - 1 + bias
        fraction = mantissa * 2 ** (mbits + 1) - 2 ** mbits
        if not 1 <= biased < 2 ** ebits or fraction != int(fraction):
            self.refuse("finite_max is not a normal value of the code format")
        return (biased << mbits) | int(fraction)

    def evaluate(self, arrays, table):
        if table is not None:
            self.refuse("a scaled quantize map takes no table")
        (array,) = arrays
        scale = self.policy["operand_scale"]
        words, x = _bf16_values(array)
        finite = ((words >> 7) & 0xFF) != 0xFF
        peak = np.max(np.abs(x), axis=self.axes, keepdims=True)
        stored = np.where(peak > 0, np.frexp(peak)[1] - 1 - scale["exponent_shift"] + scale["bias"], scale["bias"])
        if np.any((peak > 0) & ((peak < scale["minimum_absmax"]) | (stored < 0) | (stored >= scale["nonfinite_code"]))):
            self.refuse("a group's peak has no scale code in the record")
        exponent = stored - scale["bias"]
        return [self._codes(words, x, finite, exponent),
                np.broadcast_to(stored.astype(np.uint8), self.shapes[1][1]).copy()]

    def _codes(self, words, x, finite, exponent):
        codes = self.policy["codes"]
        ebits, mbits, bias = _CODES[codes["format"]]
        field = (words >> 7) & 0xFF
        q = np.ldexp(x, -np.broadcast_to(exponent, x.shape).astype(np.int64))
        mantissa, e = np.frexp(np.abs(np.where(finite, q, 0.0)))
        rounded = np.ldexp(np.rint(mantissa * 2 ** (mbits + 1)), e - (mbits + 1))
        top, rexp = np.frexp(rounded)
        biased = rexp - 1 + bias
        fraction = (top * 2 ** (mbits + 1)).astype(np.int64) - 2 ** mbits
        normal = rounded >= np.ldexp(1.0, 1 - bias)  # results below the smallest normal flush to +0
        magnitude = np.where(normal, (np.maximum(biased, 0).astype(np.int64) << mbits) | np.maximum(fraction, 0), 0)
        sign = (words >> 15).astype(np.int64) << (ebits + mbits)
        saturated = sign | self.finite_max
        code = np.where(rounded > codes["finite_max"], saturated, np.where(magnitude == 0, 0, sign | magnitude))
        code = np.where(field == 0, 0, code)                                        # zero and subnormal input
        code = np.where(finite, code, np.where((words & 0x7F) != 0, 0, saturated))  # NaN, then infinity
        return code.astype(np.uint8)


class StaticQuantize(ScaledQuantize):
    """``static_fp8_quantize`` v1: one 16-bit floating tile to the codes of ``scaled_fp8_quantize`` at the call's
    E8M0 ``scale_code``, chosen before execution; the scale result repeats that code over the tile."""

    SCALE = {"codec", "elements", "bias", "nonfinite_code", "encode", "decode"}

    def __init__(self, design, mapping):
        _MapEngine.__init__(self, design, mapping)
        policy, scale = self.policy, self.policy.get("operand_scale")
        if (set(policy) != {"model", "operand_scale", "input_scale_direction", "codes"}
                or len(self.inputs) != 1 or len(self.results) != 2
                or self.inputs[0]["kind"] != "floating" or self.inputs[0]["bits"] != 16
                or self.results[1] != {"kind": "unsigned_integer", "bits": 8}
                or policy["input_scale_direction"] != "divide"):
            self.refuse("a static quantize map has one 16-bit floating input, codes and an 8-bit scale code")
        tile = tuple(self.row["tile"])
        if (not isinstance(scale, dict) or set(scale) != self.SCALE or scale["codec"] != "E8M0"
                or scale["elements"] != prod(tile) or scale["bias"] != 127 or scale["nonfinite_code"] != 255):
            self.refuse("unsupported operand_scale record")
        self._check_codes()
        self.shapes, self.scale_code = ([tile], [tile, (1,) * len(tile)]), None

    def configured(self, configuration):
        code = configuration.get("scale_code")
        if set(configuration) != {"scale_code"} or type(code) is not int or not 0 <= code < 255:
            self.refuse("a static quantizer takes one scale_code from 0 through 254")
        engine = copy.copy(self)
        engine.scale_code = code
        return engine

    def evaluate(self, arrays, table):
        if table is not None or self.scale_code is None:
            self.refuse("a static quantizer takes its scale_code and no table")
        (array,) = arrays
        words, x = _bf16_values(array)
        exponent = np.int64(self.scale_code - self.policy["operand_scale"]["bias"])
        return [self._codes(words, x, ((words >> 7) & 0xFF) != 0xFF, exponent),
                np.full(self.shapes[1][1], self.scale_code, dtype=np.uint8)]


_MAP_ENGINES = {("bf16_unary_table", 1): UnaryTable, ("scaled_fp8_quantize", 1): ScaledQuantize,
                ("static_fp8_quantize", 1): StaticQuantize}


def map_engine(design, mapping):
    """The independent reference engine a map mapping's ``policy.model`` selects."""
    model = design.map_arithmetic(mapping)["policy"]["model"]
    engine = _MAP_ENGINES.get((model["engine"], model["version"]))
    if engine is None:
        raise ValueError(f"{design.name}.{mapping}: no reference engine {model['engine']} v{model['version']}")
    return engine(design, mapping)
