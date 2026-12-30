# Penguin

Penguin is the chip here. It pairs a Shuttle core with [Saturn](../saturn/README.md) vectors and an [Atlas](../atlas/README.md) core. The Atlas design also uses the name Penguin for its simulator.

[The system](spec/sys.py) selects the vector widths of [`saturn_ee290`](../saturn/spec/sys.py) and reads the shared VMEM geometry and address width from [Atlas](../atlas/spec/config.py). Launch buffers live separately in DRAM.

```sh
merlin design system examples/designs/penguin/spec --qualify
```

This checks the components on the CPU. The handoffs state the order that a launch must follow. Merlin does not check that order against an emitted program. The Chipyard, Atlas, and atlas-mlir sources are pinned in [`provenance/sources.json`](provenance/sources.json).

## Simulators

[Verilator](sims/cycle-accurate.json) runs EE290SimConfig and [FireSim](sims/fpga-sim.json) runs Penguin26 with its bring-up host. The Penguin performance model runs only Atlas programs, and Spike runs only host code.

Set the [host paths](.env.example) and run `merlin oot sims --target penguin --check` to see which of the two this machine can run.
