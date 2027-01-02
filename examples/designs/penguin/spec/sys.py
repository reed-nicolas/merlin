"""A Shuttle core with Saturn vectors and an Atlas core on one bus, from EE290SimPeripheralConfig in AtlasConfigs.scala."""

from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.hardware.systems import Backend, Fabric, Handoff
from merlin.contracts.model import Design

PARENT = "saturn"

# WithShuttleVectorUnit
VLEN, DLEN = 256, 128
# WithSystemBusWidth, WithSystemBusFrequency and WithCacheBlockBytes
SYSTEM_BUS_BITS, SYSTEM_BUS_HZ = 256, 500_000_000
CACHE_BLOCK_BYTES = 64
# The window that WithSerialTL maps for off-chip memory. The board behind it may have less.
DRAM_BASE, DRAM_BYTES = 0x8000_0000, 32 << 30
# PARENT selects the 512-bit profile, so the limits of saturn_ee290 are repeated here.
EE290_LIMITS = (
    "The alternate format bit is live. Base vector replay excludes alternate arithmetic.",
    "Segmented FP32/64 arithmetic reports invalid in fflags bit 0 and omits the other flags.",
    "An immediate vxsat read can precede vector completion.",
)

# The previous ECALL stays visible until the start takes effect, so the host compares the retired count.
HANDOFFS = (
    Handoff("vector", "atlas", ("write_inputs", "check_halted", "load_program", "read_retired", "fence", "start")),
    Handoff("atlas", "vector", ("store_outputs", "drain_dma", "ecall", "observe_new_ecall_halt", "fence", "use")),
)


def systems(parent: System, *, atlas: Design) -> tuple[System, ...]:
    port = (atlas.configuration or {})["parameters"]
    if port["system_bytes"] * 8 != SYSTEM_BUS_BITS:
        raise ValueError("the Atlas DMA port and the system bus have different widths")
    if DRAM_BASE + DRAM_BYTES > 1 << port["system_address_bits"]:
        raise ValueError("the Atlas DMA port cannot address all of DRAM")
    vector = parent.component("vector").vector_mode(register_bits=VLEN, dlen=DLEN, interleaved_banks=4)
    dram = Fabric(
        memory="dram", size_bytes=DRAM_BYTES, banks=1,
        issuer="vector", transport="mmio", pointer_bits=port["address_bits"], handoffs=HANDOFFS,
    )
    # Atlas fetches its own program, so it is a core and not a unit of the host.
    cores = (Core("shuttle", (vector,)), Core("atlas", (Component.bind("atlas", atlas),)))
    return (parent.derive("penguin", cores=cores, add=(Backend(atlas.name, "atlas"),), fabric=dram,
                          unresolved=EE290_LIMITS),)
