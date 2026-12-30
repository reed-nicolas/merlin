# RVV

The RISC-V vector instructions that the Saturn, Kodiak and Iris systems share. It is a complete design, six files, that leaves the width of the vector registers open.

```text
rvv/spec/                  scalable instructions, arithmetic and an active register slice
└── saturn/spec/sys.py     reference instances
    ├── kodiak/spec/sys.py two compute cores with a matrix unit and a scalar core
    └── iris/spec/sys.py   two harts with a matrix unit and a vector-only hart
```

Each child names its parent in `PARENT`. The vector component keeps one implementation digest in all four systems, and only its modes change. See [describe a system](../../../docs/01-describe-a-design/describe-a-system.md).

| Declared in [`spec/`](spec/) | Left open |
|---|---|
| Setting the vector length: `VSETVLI`, `VSETIVLI`, `VSETVL` | The register width. Each system selects it |
| Integer arithmetic, saturating sums, reductions and widening | A nonzero restart index for arithmetic |
| Floating add, subtract and multiply | Floating exception flags |
| Unit-stride and ordered indexed loads and stores of 8 to 64 bits | Fault-only-first and unordered memory access |

`config.py` declares `ScalableVector(registers=32)` and probes an active slice of eight 8-bit elements. A reserved encoding gives a compiler no permission to emit it.

Check one encoding against LLVM:

```sh
$ echo 'vadd.vv v3, v1, v2' | llvm-mc -triple=riscv64 -mattr=+v -show-encoding
	vadd.vv	v3, v1, v2                      # encoding: [0xd7,0x01,0x11,0x02]
```

The simulator sources the equations were read from are pinned in [`provenance/sources.json`](provenance/sources.json).

## Optional BF16 conversions

Export the [Saturn EE290 profile](../saturn/provenance/zvfbfmin.json) to add `vfwcvtbf16.f.f.v` and `vfncvtbf16.f.f.w` at SEW 16. The shared catalog and inherited systems keep their existing commands.

```sh
merlin design export examples/designs/rvv/spec --profile examples/designs/saturn/provenance/zvfbfmin.json --out out/rvv-bf16
```

The wider register group uses twice the live LMUL. Narrowing follows `frm` and canonicalizes NaNs. Saturn's equal-exponent widening path preserves NaN bits. A profile that follows [Zvfbfmin](https://docs.riscv.org/reference/isa/v20250508/unpriv/bfloat16.html) sets `preserve_widening_nan` to false for canonical NaNs. Both policies raise invalid on active signaling NaNs. Alternate formats and FP8 remain outside this profile.
