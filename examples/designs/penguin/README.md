# Penguin

A Shuttle core with [Saturn](../saturn/README.md) vectors and an [Atlas](../atlas/README.md) core on one system bus. Its `spec/` holds only [`sys.py`](spec/sys.py). Atlas' own pages also use the name Penguin for a simulator.

| Part | Value |
|---|---|
| `shuttle` | 256-bit vector registers and a 128-bit datapath, as in `saturn_ee290`. The `vector` role stands for the whole host core |
| `atlas` | All commands of the Atlas design |
| System bus | 256 bits at 500 MHz |
| DRAM | The 32 GiB window at `0x80000000` that the chip maps over serial TileLink |
| Handoffs | Host to Atlas and back, as ordered steps |

The numbers follow `EE290SimPeripheralConfig`, the chip's configuration in Chipyard. The bringup host in the same file has 16 GiB behind the window. The simulated `EE290SimConfig` has the same cores and bus with 64 GiB of its own.

The address width and the width of the DMA port come from the Atlas design. Loading fails when that port and the system bus differ.

The host loads and starts Atlas through **memory-mapped registers**, and Atlas then reads and writes DRAM itself. The host's steps follow the [host runtime of atlas-mlir](https://github.com/ucb-bar/atlas-mlir/blob/3b4c6aee46218449ed2ca068116b111501a4d26a/runtime/atlas_host.c) for a program it has just loaded and memory that is coherent. Programs loaded with `atlas_host_load_raw` use a marker instead of the retired count. The Atlas steps are what each program has to do before it ends. Merlin does not compare any of these steps with a program.

```sh
merlin design system examples/designs/penguin/spec --qualify
```

A system is not lowered. To compile for Atlas, pass [its design](../atlas/spec/) instead.

## Simulators

[Verilator](sims/cycle-accurate.json) runs the whole SoC and [FireSim](sims/fpga-sim.json) the chip with its bringup host. Programs run through the options of the [Atlas design](../atlas/README.md#simulators), which have the drivers.

The Chipyard and atlas-mlir sources are pinned in [`provenance/sources.json`](provenance/sources.json).
