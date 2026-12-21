"""Run with atlas-torchao eea3fae's src on PYTHONPATH and its reference pins initialized."""

from pathlib import Path

from chip.chip_ops import unary_table

from merlin.contracts import load_design
from merlin.contracts.numerics.elementwise import reference_table


def main():
    design = load_design(Path(__file__).parent / "spec")
    for name, row in design.numerics["elementwise"].items():
        if row["rounding"] == "table":
            op = "rcp" if name == "reciprocal" else name
            expected = unary_table(op).numpy().astype("<u2").tobytes()
            if reference_table(row) != expected:
                raise ValueError(f"{name} disagrees with atlas-torchao")
            print(name, len(expected) // 2, row["sha256"])


if __name__ == "__main__":
    main()
