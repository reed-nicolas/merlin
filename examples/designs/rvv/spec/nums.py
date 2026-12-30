"""Integer lane equations and optional floating conversion formats."""

from merlin.contracts.numerics import numerical_contract
from merlin.contracts.numerics.declarations import Float
from merlin.contracts.numerics.integer import Int, VectorMath, Wrap
from merlin.contracts.views import Numerics

BF16 = Float(e=8, m=7, name="bf16.raw")
FP32 = Float(e=8, m=23, name="fp32.raw")


class RvvMath(VectorMath):
    elements = (Int(8), Int(16), Int(32), Int(64))
    integer = Wrap(signed_minmax=True)


def numerics() -> Numerics:
    return numerical_contract("rvv", formats=RvvMath.formats(), unresolved=())
