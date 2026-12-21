"""Atlas software interface.

AtlasTarget binds software-visible operations to ISA instructions, arithmetic
and register-use rules.
"""

from dataclasses import dataclass

from .rows import PROGRAMS

WEIGHT = {"field": "weight_slot", "selector": "weight_slot"}
ACC = {"field": "accumulator", "selector": "accumulator"}
RESULT = {"readout": {"dtype": "bf16.raw", "bits": 16},
          "application": {"dtype": "fp32.raw", "bits": 32}, "conversion": "widen_bf16"}


@dataclass(frozen=True)
class MatrixCapability:
    """One matrix unit and the instructions that compute a tile product on it."""
    unit: str
    reduction: str
    seeded: bool  # accepts a BF16 partial sum before its first product

    def stages(self):
        unit = self.unit
        return [
            {"role": "load_weights", "instruction": f"VMATPUSH_W_{unit}", "controls": [WEIGHT]},
            *([{"role": "load_seed", "instruction": f"VMATPUSH_ABF16_{unit}", "controls": [ACC]}] if self.seeded else []),
            {"role": "first_product", "instruction": f"VMATMUL_{unit}", "controls": [WEIGHT, ACC]},
            {"role": "next_product", "instruction": f"VMATMUL_ACC_{unit}", "controls": [WEIGHT, ACC]},
            {"role": "readout", "instruction": f"VMATPOP_BF16_{unit}", "controls": [ACC]},
        ]

    def mapping(self, tile, weight_slots):
        return {
            "operation": "matmul", "tile": list(tile), "reduction": self.reduction,
            "operand_storage": "vmem", "result_storage": "vmem", "transpose_weights": True,
            "weight_slots": weight_slots, "result": RESULT, "stages": self.stages(),
        }


class AtlasTarget:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tile = (cfg.tile,) * 3           # logical M, N, K
        self.dot = (MatrixCapability("MXU0", "fp8_bf16_systolic", seeded=True),   # rounds at every PE
                    MatrixCapability("MXU1", "anchored_dot", seeded=True))       # rounds once per instruction
        self.rows = {"row_sum": "VREDSUM_ROW_BF16", "row_max": "VREDMAX_ROW_BF16"}
        self.vector = {"relu": "VRELU", "pack_fp8": "VFP8PACK",
                       "peak": self.rows["row_max"], "sum": self.rows["row_sum"],
                       "maximum": "VMAX_BF16", "subtract": "VSUB_BF16",
                       "scale": "VMUL_BF16", "bias": "VADD_BF16",
                       "exp": "VEXP", "reciprocal": "VRECIP_BF16",
                       "square": "VSQUARE_BF16", "sqrt": "VSQRT", "tanh": "VTANH",
                       "sin": "VSIN", "cos": "VCOS"}
        self.wait_instructions = ("DELAY", "DMA_WAIT_ANY")  # DMA_WAIT_ANY waits only for the selected channel

    def image_capacity(self):
        cfg = self.cfg
        # Even FP8 arguments reserve a full BF16 tile.
        slot_bytes = cfg.tile * cfg.tile * (RESULT["readout"]["bits"] // 8)
        slots, leftover = divmod(cfg.vmem_bank_bytes, slot_bytes)
        staging_bank = 2
        if leftover or cfg.vmem_banks <= staging_bank or slots < cfg.dma_channels:
            raise ValueError("VMEM banks must fit whole tile windows and DMA staging")
        return {
            "slot_bytes": slot_bytes, "input_slots": slots, "output_slots": slots,
            "imem_bytes": cfg.imem_bytes, "staging_bank": staging_bank, "staging_slots": cfg.dma_channels,
            "frame_bytes": cfg.frame_bytes, "frame_guard_bytes": cfg.frame_guard_bytes,
        }

    def software(self, parameters):
        cfg = self.cfg
        return {
            "schema": "merlin.design.sw", "target": "atlas", "configuration": parameters,
            "memories": {"vmem": {"bytes": cfg.vmem_bytes, "banks": cfg.vmem_banks,
                                  "row_elements": cfg.vmem_line_bytes, "format": "operand",
                                  "address_unit": {"kind": "word", "bytes": 4}}},
            "address_spaces": {"host": {"unit": "byte", "bytes_per_unit": 1},
                               "instruction": {"unit": "word", "bytes_per_unit": 4},
                               "scalar": {"unit": "byte", "bytes_per_unit": 1},
                               "vmem_word": {"unit": "word", "bytes_per_unit": 4},
                               "vector": {"unit": "line", "bytes_per_unit": cfg.vmem_line_bytes}},
            "row_programs": PROGRAMS,
            "authored_mappings": {
                "pack_head": {
                    "operation": "atlas.quantize_act", "input": "bf16",
                    "results": [["f8E4M3FN", 0], ["i32", 2]],
                    "attributes": {
                        "code_dtype": "float8_e4m3fn", "exponent_dtype": "int32", "weight_format": "atlas_e4m3",
                        "m2m.literal.mode": '"dynamic"', "m2m.literal.reduce": '"head"', "m2m.literal.rule": '"ref"',
                        "m2m.literal.static_exp": "null", "m2m.literal.code_dtype": '"float8_e4m3fn"',
                        "m2m.literal.tag": '""', "m2m.literal.rows": "32",
                    },
                    "instructions": ["VREDMAX_ROW_BF16", "VREDMAX_BF16", "VREDMIN_ROW_BF16",
                                     "VREDMIN_BF16", "SELD", "VFP8PACK"],
                },
            },
            "elementwise_mappings": {
                name: {"semantics": name, "columns": cfg.tile, "max_rows": cfg.tile, "instruction": {"id": mnemonic}}
                | ({"result_shape": [cfg.tile, 1]} if name in self.rows else {})
                for name, mnemonic in (self.vector | self.rows).items()
            },
            "mappings": {f"{dot.unit.lower()}_matmul": dot.mapping(self.tile, cfg.weight_slots) for dot in self.dot},
            "programming": {
                "image_capacity": self.image_capacity(),
                "independent_dispatches": True,
                "ingress": "host_run_csr", "issue_order": "in_order", "hazard_policy": "software_scheduled",
                "retirement": "scalar_issue_with_asynchronous_engine_completion",
                "wait_instructions": list(self.wait_instructions),
                "completion": {
                    "buffers": "tagged_dma_retirement",
                    "result_ready": {"region": "dma.transfer"},
                    "scalar_halt": {"byte_offset": 8, "mask": 1,
                                    "read": "host.csr_read"},
                    "visibility": {"unresolved": {
                        "subject": "platform_memory_contract",
                        "reason": "Bind the DRAM aperture, cache visibility and bus response guarantees or error "
                                  "recovery. Drain DMA before reset or isolate all pre-reset responses, including "
                                  "on the reset edge."}},
                },
            },
            "unresolved": ["MREG allocation, register-pair layout and software dependency obligations are not yet "
                           "modeled by the public allocation check.",
                           "Bind platform memory visibility before claiming completed device execution."],
        }
