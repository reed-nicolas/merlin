"""Storage views for an active strip. Enclosing systems select VLEN."""

from merlin.contracts.architecture import DirectPort, LaneArchitecture, Lanes, Option
from merlin.contracts.views import Record

from .config import BF16_PROFILE, RVV, RvvConfig
from .isa import BfloatConversions, RvvISA
from .nums import RvvMath


class RvvSoftware(LaneArchitecture[RvvConfig, RvvISA]):
    name = "rvv"
    unresolved = ("Physical vector register banking and completion are unknown.",)
    port = DirectPort(registers="host")

    def lanes(self) -> Lanes:
        cfg = self.cfg
        words = RvvMath.lanes(vl=cfg.vl, sew=cfg.sew)
        return Lanes("vector", RVV, bits=cfg.sew, words=words, feedback=True, prefix="vector_")

    def profile(self, profile: Record) -> Option:
        selected = BF16_PROFILE.select(profile)
        preserve = selected.resources.get("preserve_widening_nan")
        if selected.resources.get("zvfbfmin") is not True or type(preserve) is not bool:
            raise ValueError("expected Zvfbfmin and an explicit widening NaN policy")
        return Option("vector_profile", selected, (BfloatConversions(preserve_nan=preserve),))
