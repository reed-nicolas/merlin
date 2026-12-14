"""Export an Atlas example design for adjacent projections sharing a BF16 input."""

import argparse
from pathlib import Path

from merlin.contracts import load_design, write_design


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    design = load_design(Path(__file__).resolve().parents[1] / "spec")
    design.software["tile_chains"]["shared_input"] = ["vpu_quantize_static"]
    write_design(design, parser.parse_args().output)
