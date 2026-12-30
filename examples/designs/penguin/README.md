# Penguin

Penguin is the chip here. It pairs a Shuttle core with [Saturn](../saturn/README.md) vectors and an [Atlas](../atlas/README.md) core. The Atlas design also uses the name Penguin for its simulator.

[The system](spec/sys.py) selects the 256-bit vector registers and 128-bit datapath of `saturn_ee290`. Both cores can address the six banks of VMEM. The launch buffers in DRAM are separate.

```sh
merlin design system examples/designs/penguin/spec --qualify
```

This checks the components on the CPU. The handoffs state the order that a launch must follow. Merlin does not check that order against an emitted program. The Chipyard, Atlas, and atlas-mlir sources are pinned in [`provenance/sources.json`](provenance/sources.json).
