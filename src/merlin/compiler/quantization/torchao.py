"""Bind a selected floating tile contract to a real TorchAO graph rule."""

from math import prod

import numpy as np
import torch

from merlin.common.digest import canonical_sha256
from merlin.compiler.interface.tiles import reference_recipe
from merlin.contracts.dialects.virtual import virtual_tile_signatures
from merlin.contracts.numerics.recipes import floating_recipe


def pack_finite_fp8(value, profile):
    """Atlas's identity-scale E4M3 conversion, using TorchAO for the cast."""
    from torchao.float8.float8_utils import to_fp8_saturated

    limit = profile["max_magnitude"]
    finite = value.clamp(-limit, limit)
    normal_or_zero = torch.where(finite.abs() < profile["flush_below"], finite * 0.0, finite)
    return to_fp8_saturated(normal_or_zero, torch.float8_e4m3fn)


def _encode_mx(signature, scale, lhs, rhs):
    from mx_gemmini_support.merlin_operands import encode_fp8, encode_packed

    if signature.packed_format:
        return encode_packed(signature, scale, lhs, rhs)[0]
    return encode_fp8(signature, scale, lhs, rhs)


# Export keeps the host packer explicit and type-checked. Device tile lowering
# starts at its two physical payloads, which can also be captured independently.
_encoders = {}


@torch.library.custom_op("merlin_quantization::mx_operands", mutates_args=())
def mx_operands(lhs: torch.Tensor, rhs: torch.Tensor, contract: str) -> tuple[torch.Tensor, torch.Tensor]:
    signature, scale = _encoders[contract]
    if any(not torch.isfinite(operand).all() for operand in (lhs, rhs)):
        raise ValueError("the selected MX operand encoder requires finite inputs")
    return _encode_mx(signature, scale, lhs, rhs)


@mx_operands.register_fake
def _abstract_mx_operands(lhs, rhs, contract):
    signature, _ = _encoders[contract]
    a, w, _ = signature.shapes
    return lhs.new_empty(a, dtype=torch.int8), rhs.new_empty(w, dtype=torch.int8)


class FloatingTileQuantization(torch.nn.Module):
    """Use the selected encoder and typed arithmetic for one logical matmul tile."""

    def __init__(self, design, mapping):
        super().__init__()
        self.signature = virtual_tile_signatures(design).get(mapping)
        if self.signature is None or self.signature.result != "bf16" or self.signature.seeded:
            raise ValueError(f"{design.name}.{mapping} needs a separate numerical provider")
        self.recipe = reference_recipe(design, mapping)
        self.identity = (design.name, mapping, design.sha256, self.recipe["contract_sha256"])
        self.profile = floating_recipe(design, mapping)
        self.scale = design.numerics["policy"].get("operand_scale")
        if self.signature.lane_precision:
            if self.scale is None or self.scale["exponent_shift"] != 0:
                raise ValueError("the selected MX operand encoder requires unshifted E8M0 scales")
            self.encoding = canonical_sha256({"tile": self.identity, "scale": self.scale})
            _encoders[self.encoding] = self.signature, self.scale.copy()
        elif self.profile is None:
            raise ValueError(f"{design.name}.{mapping} has no executable floating operand encoder")

    def encode(self, lhs, rhs):
        """Pack both live operands to their physical tile types."""
        if self.signature.lane_precision:
            return mx_operands(lhs, rhs, self.encoding)
        torch._assert_async(torch.isfinite(lhs).all() & torch.isfinite(rhs).all(),
                            "the selected FP8 operand encoder requires finite inputs")
        weight = rhs.T if self.signature.transposed else rhs
        return pack_finite_fp8(lhs, self.profile), pack_finite_fp8(weight, self.profile)

    def forward(self, lhs, rhs):
        from m2m.contract_tile import tile

        activation, weight = self.encode(lhs, rhs)
        return tile(activation, weight, *self.identity)

    def _check(self, node):
        m, n, k = self.signature.mnk
        for operand, shape in zip(node.args, ((m, k), (k, n)), strict=True):
            value = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
            if (not isinstance(value, torch.Tensor) or value.shape != shape
                    or value.dtype != torch.float32 or value.device.type != "cpu"):
                return f"expected logical CPU FP32 operand with shape {shape}"
        return None

    def rule(self):
        """Bind the tile encoder and arithmetic to an exact ATen overload."""
        from m2m.quantize.authored import AuthoredRule

        return AuthoredRule(
            operator=torch.ops.aten.matmul.default,
            replacement=self,
            check=self._check,
            name=".".join(self.identity[:2]),
            result_dtype=torch.bfloat16,
        )

    def quantizer(self):
        """Return the TorchAO quantizer for this logical matmul."""
        from m2m.quantize.authored import AuthoredQuantizer

        return AuthoredQuantizer([self.rule()])


_scaled = {}


@torch.library.custom_op("merlin_quantization::scaled_operands", mutates_args=())
def scaled_operands(lhs: torch.Tensor, rhs: torch.Tensor, contract: str) -> tuple[torch.Tensor, torch.Tensor,
                                                                                    torch.Tensor, torch.Tensor]:
    return _scaled[contract].encode(lhs, rhs)


@scaled_operands.register_fake
def _abstract_scaled_operands(lhs, rhs, contract):
    adapter = _scaled[contract]
    return (lhs.new_empty(lhs.shape, dtype=torch.uint8), lhs.new_empty(adapter.scale_shape, dtype=torch.uint8),
            rhs.new_empty(rhs.shape, dtype=torch.uint8), rhs.new_empty((len(rhs), 1), dtype=torch.int32))


@torch.library.custom_op("merlin_quantization::scaled_tile", mutates_args=())
def scaled_tile(lhs: torch.Tensor, lhs_scale: torch.Tensor, rhs: torch.Tensor, rhs_scale: torch.Tensor,
                bias: torch.Tensor | None, contract: str) -> torch.Tensor:
    from merlin.verification.tile import scaled_tile as reference

    adapter = _scaled[contract]
    arrays = [t.numpy() for t in (lhs, lhs_scale, rhs, rhs_scale)]
    arrays += [] if bias is None else [bias.view(torch.int16).numpy()]
    return torch.from_numpy(reference(adapter.design, adapter.mapping, *arrays).view("<i2")).view(torch.bfloat16)


@scaled_tile.register_fake
def _abstract_scaled_tile(lhs, lhs_scale, rhs, rhs_scale, bias, contract):
    return lhs.new_empty((len(lhs), len(rhs)), dtype=torch.bfloat16)


class ScaledLinearQuantization(torch.nn.Module):
    """Encode a linear's BF16 input and weight rows with the design's declared quantizer map and apply its scaled tile.

    ``exponents`` holds the input's scale exponent and one exponent per weight row; without it the declared map must
    derive them.
    """

    def __init__(self, design, mapping, exponents=None):
        from merlin.verification.tile import map_engine

        super().__init__()
        self.design, self.mapping = design, mapping
        self.signature = virtual_tile_signatures(design).get(mapping)
        self.scale = design.reduction_policy(mapping)["scale"]["operands"]
        self.recipe = reference_recipe(design, mapping)
        self.identity = (design.name, mapping, design.sha256, self.recipe["contract_sha256"])
        self.profile = None
        m, n, k = self.signature.mnk
        lhs, rhs = self.scale["lhs"], self.scale["rhs"]
        operand = design.numerics["reductions"][design.software["mappings"][mapping]["reduction"]]["operand"]
        maps = [name for name, row in design.software["mappings"].items() if design.is_map(name)
                and design.map_arithmetic(name)["results"] == [operand, lhs["format"]] and tuple(row["tile"]) == (m, k)]
        engine = map_engine(design, maps[0]) if len(maps) == 1 else None
        record = engine.policy["operand_scale"] if engine else {}
        if (not self.signature.transposed or (record.get("codec"), record.get("bias")) != (lhs["codec"], lhs["bias"])
                or m * k != lhs["elements"] * prod(engine.shapes[1][1])
                or (rhs["codec"], rhs["elements"]) != ("exponent", k)):
            raise ValueError(f"{design.name}.{mapping} declares no single quantizer map for its scaled operands")
        self.code_bias, self.scale_shape = record["bias"], engine.shapes[1][1]
        lhs_exponent, rhs_exponents = exponents or (None, [None] * n)
        exponents = [None if e is None else int(e) for e in (lhs_exponent, *rhs_exponents)]
        if len(exponents) != n + 1:
            raise ValueError(f"{design.name}.{mapping} takes one exponent per weight row")
        self.engines = [engine.configured({} if e is None else {"scale_code": e + self.code_bias}) for e in exponents]
        self.encoding = canonical_sha256({"tile": self.identity, "exponents": exponents})
        _scaled[self.encoding] = self

    def encode(self, lhs, rhs):
        """Codes and scales of the BF16 input and of each BF16 weight row."""
        (codes, scale), *rows = (engine.evaluate([value.contiguous().view(torch.int16).numpy().view("<u2")], None)
                                 for engine, value in zip(self.engines, (lhs, *rhs.split(1)), strict=True))
        weights = np.concatenate([row for row, _ in rows])
        exponents = np.array([[row_scale.flat[0]] for _, row_scale in rows], np.int32) - self.code_bias
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (codes, scale, weights, exponents))

    def forward(self, lhs, rhs, bias=None):
        operands = scaled_operands(lhs.to(torch.bfloat16), rhs.to(torch.bfloat16), self.encoding)
        return scaled_tile(*operands, None if bias is None else bias.to(torch.bfloat16), self.encoding)

    def _check(self, node):
        m, n, k = self.signature.mnk
        for operand, shape in zip(node.args, ((m, k), (n, k), (n,))):
            value = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
            if operand is not None and (not isinstance(value, torch.Tensor) or value.shape != shape
                                        or value.dtype != torch.float32 or value.device.type != "cpu"):
                return f"expected logical CPU FP32 operand with shape {shape}"
        return None

    def rule(self):
        """Bind the declared quantizer map and scaled tile to a linear of one tile."""
        from m2m.quantize.authored import AuthoredRule

        return AuthoredRule(operator=torch.ops.aten.linear.default, replacement=self, check=self._check,
                            name=".".join(self.identity[:2]), result_dtype=torch.bfloat16)

    def quantizer(self):
        """Return the TorchAO quantizer for this logical linear."""
        from m2m.quantize.authored import AuthoredQuantizer

        return AuthoredQuantizer([self.rule()])
