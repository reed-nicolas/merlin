"""Atlas beside a Shuttle core with Saturn vectors, as in Chipyard's EE290SimConfig."""

from merlin.contracts.hardware.components import Component, Core, System
from merlin.contracts.hardware.systems import Backend, Fabric, Handoff
from merlin.contracts.model import Design

PARENT = "saturn"

# A placed image must finish its DMA before ECALL. The host must distinguish the new halt from the previous one.
HANDOFFS = (
    Handoff("vector", "atlas", ("write_inputs", "check_halted", "load_program", "read_retired", "fence", "start")),
    Handoff("atlas", "vector", ("store_outputs", "drain_dma", "ecall", "observe_new_ecall_halt", "fence", "use")),
)


def systems(parent: System, *, atlas: Design) -> tuple[System, ...]:
    # The loader passes saturn. Select the widths of saturn_ee290.
    host = parent.component("vector").vector_mode(register_bits=256, dlen=128)
    device = Component.bind("atlas", atlas)
    # The host can address VMEM directly. Launch buffers in DRAM are outside this window.
    vmem = atlas.software["memories"]["vmem"]
    fabric = Fabric(
        memory="vmem", size_bytes=vmem["bytes"], banks=vmem["banks"],
        issuer="vector", transport="mmio",
        pointer_bits=atlas.software["configuration"]["address_bits"], handoffs=HANDOFFS,
    )
    cores = (Core("shuttle", (host,)), Core("atlas", (device,)))
    return (parent.derive("penguin", cores=cores, add=(Backend(atlas.name, "atlas"),), fabric=fabric),)
