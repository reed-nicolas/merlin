"""Export a design with a BF16 activation between two packed projections."""

import argparse
from pathlib import Path

from merlin.contracts import load_design, write_design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    design.numerics["tile_functions"]["gelu_tanh"] = {
        "algorithm": "bf16_lookup",
        "sha256": "ca2fe59039497b5dc9230127bf78bda35ece32e0a03a54c1753aee599973db07",
    }
    operations = design.software["tile_operations"]
    operations["vpu_gelu_tanh"] = {
        "function": "gelu_tanh", "tile": operations["vpu_relu"]["tile"],
        "instructions": ["VMUL_BF16", "VADD_BF16", "VTANH"],
    }
    rules = design.software["tile_chains"]
    rules["next"]["mxu1_scaled_bias"].append("vpu_gelu_tanh")
    rules["next"]["vpu_gelu_tanh"] = ["vpu_quantize_static"]
    write_design(design, parser.parse_args().output)
