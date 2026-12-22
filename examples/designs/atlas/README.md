# Atlas

Merlin reads the compiler views in `spec/` directly. [isa.py](spec/isa.py) describes the scalar, DMA, vector and matrix instruction words of the selected design.

The virtual tile dialect models MXU0's ordered FP8-to-BF16 multiply-add and MXU1's anchored reduction. Their numerical contracts specify where rounding happens and when a continuation consumes a BF16 partial. The machine dialect describes encoded instructions and operand constraints. A backend supplies tile allocation, scheduling and executable code generation.

## Generate and verify the dialects

From the Merlin checkout:

```sh
SPEC=examples/designs/atlas/spec
OOT=out/scratch/atlas-compiler

merlin design inspect "$SPEC"
merlin oot new "$OOT" --target atlas --flavor xdsl --levels auto \
  --design "$SPEC" --input merlin.placed
python -m pytest "$OOT/tests/machine" "$OOT/tests/tile"
```

With LLVM/MLIR installed, build the native verifiers from the generated ISA CMake project. `machine-opt --encode` checks an ordered stream; `--encode-words` encodes independent instructions. The [native dispatch notebook](../../tutorials/02b-dispatch-and-native-validation.ipynb) checks a complete K64 MXU1 reduction on a ResNet-50 tile and compares reloading and retaining the rounded partial.

## Extract RTL facts and lift kernels

```sh
merlin circt extract --design examples/designs/atlas --fir "$ATLAS_FIR" \
  --source-root "$ATLAS_SOURCE_ROOT" --out out/tools/circt/atlas
merlin cca lift --words "$ATLAS_WORDS" --target examples/designs/atlas/cca.json \
  --facts out/tools/circt/atlas --out out/tools/cca/atlas
merlin cca show out/tools/cca/atlas
merlin cca analyze out/tools/cca/atlas --out out/tools/cca/atlas
```

CIRCT extraction identifies decoder masks, operand fields, memories and compute geometry. CCA follows scalar control flow, including the branch delay slot, and uses the ISA and RTL facts to decode commands and operand indices. A device write may make later scalar values unknown. The [CCA notebook](../../tutorials/07-cca.ipynb) assembles and lifts pinned upstream kernels and shows where each run stops.

For aligned DMA and vector moves, the analysis reports exact VMEM and matrix-register row ranges. A DMA command reaches a consumer only after the wait for its channel. The modeled MXU commands expose their matrix-register operands while marking weight and accumulator slots unresolved, so the analysis stops any retention claim at those instructions. [Atlas effect bindings and RTL provenance](cca.json)

[Simulator configuration](sims/) · [Source provenance](provenance/)

## Evaluate row operations

Run the Atlas reference from the Merlin checkout with NumPy.

```python
import numpy as np
from examples.designs.atlas.spec.rows import evaluate

x = np.array([[0, -0., -1000, -np.inf]], dtype=np.float32)
assert evaluate("softmax", x).tolist() == [[0x3f00, 0x3f00, 0, 0]]
```

The [reference](spec/rows.py) accepts FP32 or raw BF16 rows and returns BF16 words.
For `residual_add`, pass raw BF16 tiles of the same shape as `data` and `residual`.
It reuses the truncating `bias` mapping with two tile inputs to `VADD_BF16`.
Pass the exported `epsilon` for `layer_norm` and `rms_norm`.
Both GELU approximations use `gelu_tanh`, with two multiplies for the cube.
For `sigmoid` and `silu`, subtract the input from zero, floor at -128, apply VEXP, add one, and take the reciprocal.
SiLU multiplies this gate by the original input.
For a sinusoidal embedding, compute `angle = evaluate("phase", steps, frequencies=freq)` once.
VMUL rounds both operands before multiplication.
Pass the BF16 words to the unary tables with `evaluate("sin", angle)` and `evaluate("cos", angle)`.
The software view lists each program's inputs and ordered instructions in `row_programs`.
Each reduction produces one BF16 word per register pair before reducing the partials.

## Check the unary tables

The unary references contain every little-endian BF16 output in input word order.
Each `spec/tables/NAME.bin.xz` is `lzma.compress` of `rtl-math/src/tables/NAME.bin` in Penguin `6184baa`, with Python's default settings.
With the pinned reference submodules of atlas-torchao `eea3fae` initialized and its `src` on `PYTHONPATH`, run `python examples/designs/atlas/check_tables.py` to compare all words.
For VSIN and VCOS, atlas-torchao differs on 1,024 encodings per table starting at magnitude 65,536.
The RTL's `SinCos.scala` keeps the shifted angle and its negation as signed 29-bit values, and atlas-torchao does not. Penguin agrees with the RTL.
The check pins the exact differences across all inputs.
