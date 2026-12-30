"""A common active vector slice, independent of each enclosing chip's VLEN."""

from dataclasses import dataclass

from merlin.contracts.hardware.configuration import Dimensions
from merlin.contracts.hardware.lanes import ScalableVector
from merlin.contracts.hardware.profile import Profile
from merlin.contracts.views import Configuration

from .isa_encoding import VECTOR_REGISTERS, RvvEncoding
from .nums import RvvMath


@dataclass(frozen=True)
class RvvConfig(Dimensions):
    vl: int = 8
    sew: int = 8

    def __post_init__(self) -> None:
        super().__post_init__()
        widths = tuple(element.bits for element in RvvMath.elements)
        if self.sew not in widths:
            raise ValueError(f"the indexed active slice requires SEW in {widths}")


RVV = ScalableVector(registers=VECTOR_REGISTERS, control=RvvEncoding.vtype)
CONFIG = RvvConfig()
BF16_PROFILE = Profile(
    schema="rvv.target_profile.v1", transport="vector", qualification="structural_unqualified",
    revisions={"vector_revision": "vector unit", "float_revision": "floating-point unit"},
    sources=("FPConv.scala", "RecFNToRecFN.scala"),
)


def configuration(cfg: RvvConfig) -> Configuration:
    return cfg.configuration("rvv", xlen=64, unresolved=())
