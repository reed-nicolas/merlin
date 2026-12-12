"""Execute contract-bound tiles in the independent interface reference."""

import hashlib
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
    if name not in ("m2m_contract.tile", "merlin_iface.tile"):
        return None
    unit, mapping = (op.attributes[name].data for name in ("unit", "mapping"))
    design = designs.get(unit)
    if design is None:
        raise ReferenceError(f"no selected design for tile unit {unit}")
    if op.attributes["design_sha256"].data != design.sha256:
        raise ReferenceError(f"{unit}.{mapping} has a different selected design")
    if design.is_map(mapping):
        return _evaluate_map(design, unit, mapping, tables.get((unit, mapping)), op, env)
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


def _operand(unit, mapping, value, env):
    array = np.asarray(env[id(value)])
    dtype = np.dtype(storage_dtype(str(value.type.element_type))).newbyteorder("<")
    if array.dtype != dtype or array.shape != value.type.get_shape():
        raise ReferenceError(f"{unit}.{mapping} operand differs from its declared tensor type")
    return array


def _evaluate_map(design, unit, mapping, table, op, env):
    try:
        engine = map_engine(design, mapping)
    except ValueError as error:
        raise ReferenceError(str(error)) from error
    inputs, results = engine.shapes
    abi = [(tuple(shape), _element(fmt)) for shape, fmt in zip((*inputs, *results), (*engine.inputs, *engine.results), strict=True)]
    if [(tuple(v.type.get_shape()), str(v.type.element_type)) for v in (*op.operands, *op.results)] != abi:
        raise ReferenceError(f"{unit}.{mapping} differs from the numerical reference ABI")
    arrays = [_operand(unit, mapping, value, env) for value in op.operands]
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
        scale, codes = policy.get("operand_scale"), policy.get("codes")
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
        if (not isinstance(codes, dict)
                or set(codes) != {"format", "rounding", "finite_max", "subnormal", "nan", "infinity"}
                or codes["format"] not in _CODES or codes["format"] != self.results[0].get("name")
                or self.results[0]["bits"] != 1 + sum(_CODES[codes["format"]][:2])
                or (codes["rounding"], codes["subnormal"], codes["nan"], codes["infinity"])
                != ("rne", "flush_to_positive_zero", "positive_zero", "saturate")):
            self.refuse("unsupported codes record")
        self.finite_max = self._encode_magnitude(float(codes["finite_max"]))
        tile = tuple(self.row["tile"])
        rank = next((r for r in range(1, len(tile) + 1) if prod(tile[len(tile) - r:]) == scale["elements"]), None)
        if rank is None:
            self.refuse("operand_scale elements are not a trailing block of the tile")
        self.axes = tuple(range(len(tile) - rank, len(tile)))
        self.shapes = ([tile], [tile, tile[:len(tile) - rank] + (1,) * rank])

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
        scale, codes = self.policy["operand_scale"], self.policy["codes"]
        ebits, mbits, bias = _CODES[codes["format"]]
        words, x = _bf16_values(array)
        field = (words >> 7) & 0xFF
        finite = field != 0xFF
        peak = np.max(np.abs(x), axis=self.axes, keepdims=True)
        stored = np.where(peak > 0, np.frexp(peak)[1] - 1 - scale["exponent_shift"] + scale["bias"], scale["bias"])
        if np.any((peak > 0) & ((peak < scale["minimum_absmax"]) | (stored < 0) | (stored >= scale["nonfinite_code"]))):
            self.refuse("a group's peak has no scale code in the record")
        exponent = stored - scale["bias"]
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
        return [code.astype(np.uint8), np.broadcast_to(stored.astype(np.uint8), self.shapes[1][1]).copy()]


_MAP_ENGINES = {("bf16_unary_table", 1): UnaryTable, ("scaled_fp8_quantize", 1): ScaledQuantize}


def map_engine(design, mapping):
    """The independent reference engine a map mapping's ``policy.model`` selects."""
    model = design.map_arithmetic(mapping)["policy"]["model"]
    engine = _MAP_ENGINES.get((model["engine"], model["version"]))
    if engine is None:
        raise ValueError(f"{design.name}.{mapping}: no reference engine {model['engine']} v{model['version']}")
    return engine(design, mapping)
