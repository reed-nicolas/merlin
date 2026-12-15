"""Export an Atlas design for a product of two projections of one input."""

import argparse
from pathlib import Path

from merlin.contracts import load_design, write_design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    design.numerics["tile_functions"]["multiply"] = "bf16_mul_rne"
    operations = design.software["tile_operations"]
    operations["vpu_mul"] = {
        "function": "multiply", "tile": operations["vpu_relu"]["tile"], "instructions": ["VMUL_BF16"],
    }
    rules = design.software["tile_chains"]
    rules["shared_input"] = ["vpu_quantize_static"]
    rules["exits"].append("vpu_mul")
    rules["joins"] = {"vpu_mul": "mxu1_scaled_bias"}
    write_design(design, parser.parse_args().output)
