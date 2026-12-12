# Shared design descriptions

Gemmini's authored Python files in `examples/designs/gemmini/spec/` build its compiler contract using Merlin and the Python standard library. Give that directory directly to Merlin. Atlas and MX-Gemmini retain compiler views in `spec/public/`. The declarations below describe the flat format used by portable exports and custom designs. Merlin reads those files as data.

| File | Public declaration | Responsibility |
| --- | --- | --- |
| `config.py` | `CONFIG` | Selected parameters, named constants, derived geometry and parameter domains |
| `sw.py` | `SOFTWARE` | Memories, operation mappings, instruction controls and programming model, using the selected configuration |
| `nums.py` | `NUMERICS` | Formats, scalar arithmetic, reduction rules and numerical policy |
| `isa.py` | `ISA` | Ordered instruction encodings, source-register payloads and operand constraints |
| `app.py` | `APPLICATION` | Required cases, workload stages and output acceptance |

An `ISA` instruction row may also carry `compiler_use`: `{'policy': 'forbidden' | 'allowed', 'reason': ...}`, whether the design's compilers (Merlin's backend and an agent's compiler) may emit that instruction. A row without it is allowed. A forbidden instruction stays in the ISA, so tools still decode, generate and recognize it; Merlin's compiler refuses it, the agent experiments grade it, and every refusal cites `isa.<id>.compiler_use` (`merlin.contracts.isa.policy`). Gemmini forbids its hardware loops, `LOOP_WS` and `LOOP_CONV_WS` with their configuration commands. MX-Gemmini marks the same loops, and its MX-only loop configuration commands, `allowed`: its projection is a native loop. `merlin design machine` keeps every instruction as an op and carries the policy: each operation of `machine.json` repeats its instruction's `compiler_use`, and a forbidden op's TableGen summary and xDSL docstring say so. The policy is part of the ISA view that `isa_sha256` hashes, so changing it makes generated dialects stale. The field is Merlin's annotation, not a hardware fact, so the SpecIR agreement checks (`tests/integration/contracts/check_source.py`, `check_shared.py`) leave it out of the compared and SpecIR-read records.

Address units carry byte sizes. Gemmini local rows contain 16 operand bytes or 64 accumulator bytes. Atlas VMEM operands use four-byte words, while vector storage also has a 32-byte line view. These units are explicit in `SOFTWARE.address_spaces`; consumers must not treat an encoded row, word or line address as a byte address.

`SOFTWARE.storage_resources` optionally declares physical storage controlled by hardware, such as MX-Gemmini's scale memory. Each record gives `bytes`, `banks`, `row_bytes`, and the exact `rtl_fact` identifier in the CIRCT extraction. When RTL is supplied, Merlin requires the named storage fact and compares capacity, bank count, row width and bank depth. The schedule machine records the comparison in its provenance. These resources are outside the allocatable memories used for tile placement. Logical windows, banking conflicts and timing require their own checks.

The enclosing schema is `merlin.design`. Each view carries its own schema (`merlin.design.sw`, `merlin.design.nums`, `merlin.design.isa`, `merlin.design.app`, and `merlin.design.config` for `config.py`) and the same target identity. `merlin.contracts.Design.validate()` checks the cross-references, instruction fields, controls, memory geometry, numerical signatures and test mappings. This is description validation, not a proof of correspondence with RTL.

## Authoring

The files can contain a docstring, assignments, lists, dictionaries, bounded integer arithmetic and imports between the views and `config.py`. Integer `min`, `max`, `bit_length`, scalar comparisons and conditional constants are also interpreted as data. Configuration assertions check boolean expressions without executing Python statements. The only other permitted imports are the public constructors `signed`, `unsigned`, `floating`, `scalar` and `fields` from `merlin.contracts`. Unsigned formats also describe raw storage words and packed operand bytes without asserting integer arithmetic. A scalar constructor captures a restricted integer expression into a record. It does not execute that expression as Python.

`CONFIG` uses `merlin.design.config`. Its `parameters` dictionary is the selected software configuration, imported directly by `sw.py`. Its `constants` dictionary records named source facts, including derived row counts and address widths. `domains` distinguishes architectural, microarchitectural, derived and fixed parameters. A finite `values` list describes source-supported choices, not a claim that Merlin has qualified every choice. For example, Gemmini declares mesh dimensions 8 and 16, but the shipped instruction layout is the selected 16-lane snapshot.

The ISA contains a fixed `configuration_sha256` over the canonical `constants`, `parameters` and `domains` dictionaries. The reader rejects changed configuration data paired with that old catalog. Selecting a different hardware configuration requires regenerating the instruction fields and checking the resulting description against its source. Recomputing the hash alone is not qualification. The hash must not be calculated dynamically inside `isa.py`, since that would hide stale layouts. Existing four-file descriptions remain readable when they have neither a configuration file nor an ISA configuration binding.

For example, Gemmini's `nums.py` declares the operand and intermediate widths once and captures its MAC equation:

```python
MAC = scalar(
    "mac", [("lhs", 8, True), ("rhs", 8, True), ("partial", 20, True)],
    [20, True], "((partial + lhs * rhs + sign) & mask) - sign",
    constants={"sign": 1 << 19, "mask": (1 << 20) - 1},
)
```

The emitted scalar record has `name`, `arguments`, `result` and `expression`, the same fields consumed by SpecIR's `ScalarFunction`. Binary intermediate expressions wrap to signed i64. Arguments have explicit widths and signedness, and the return is narrowed to its declared type. This first evaluator covers pure scalar integer equations. It supplies no floating-point or arbitrary-function fallback.

`isa.py` uses `fields` for rows of `(name, low bit, width, optional constraints)`. Shared layouts are declared once and referenced by instruction records. Those records retain the operand and payload structure used by SpecIR's native instruction codec. The public codec validates layout, bounds, alignment, selector consistency and decoder priority. It does not evaluate the hardware's command preconditions or completion events.

`load_design(path)` assembles the Gemmini spec shipped with the checkout and parses portable declarations as data. `write_design(design, fresh_path)` exports the public format as a flat directory, including configuration when present. The semantic digest covers all resolved views and configuration data. The file hashes identify the public inputs used by the compiler.

## Map mappings

A `SOFTWARE.mappings` row with `operation: 'map'` declares an elementwise or grouped tile function instead of a matrix product. Its fields are `tile` (rank 2), `arithmetic`, `operand_storage`, `result_storage` and `stages`. `arithmetic` names an entry of `NUMERICS.maps`, which lists `inputs` and `results` as format names from `NUMERICS.formats` and a `policy` whose `model` (`engine` and integer `version`) selects Merlin's reference engine. An unknown engine or version is refused.

A bound map tile is a `merlin_iface.tile` with one operand per declared input, each of the mapping's tile shape, and one result per declared result, in the shapes the engine gives. Every operand and result is stored as its declared format's element type; the reference refuses any other shape or element type.

- `bf16_unary_table` v1 takes one 16-bit floating input and returns one 16-bit floating result by table lookup. `policy.table_sha256` is the SHA-256 of the 65,536 little-endian result words in input order. The caller binds the words with `merlin.verification.tile.evaluator(designs, tables)` or `merlin.api.lower(..., tables=tables)`, keyed by `(unit, mapping)`; words with another digest are refused, and Merlin holds no table of its own.
- `scaled_fp8_quantize` v1 takes one 16-bit floating input and returns codes in the format of `policy.codes` and one `unsigned(8)` E8M0 scale code per group. `policy.operand_scale` has the E8M0 record fields `codec`, `elements`, `bias`, `minimum_absmax`, `nonfinite_code`, `exponent_shift`, `encode` and `decode`. The integer `elements` is the size of the trailing block of the tile that shares one scale code, so the scale result keeps the leading extents and has extent 1 in the grouped ones. The scale code is floor(log2(peak)) - `exponent_shift` + `bias`, where peak is the largest finite magnitude in the group, or `bias` when the peak is 0, and codes round each value divided by 2^(code - bias) to nearest even. A group whose nonzero peak is below `minimum_absmax`, or whose code is not below `nonfinite_code`, is refused, as are `elements` that are not a trailing block of the tile.
- `static_fp8_quantize` v1 takes one 16-bit floating input and returns the codes of `scaled_fp8_quantize` at one E8M0 scale code that the call chooses, and that code as a `[1, 1]` `unsigned(8)` scale. `policy.operand_scale` has `codec` `E8M0`, `elements` equal to the whole tile, `bias` 127, `nonfinite_code` 255, `encode` and `decode`. The bound tile carries `configuration = {scale_code = c}` with 0 <= c <= 254, and codes round each value divided by 2^(c - 127) to nearest even; a missing, extra, or out-of-range configuration entry is refused. Other engines take no configuration.

Map rows have no reduction, so matrix-only consumers (`Design.matrix_mappings()`: dispatch discovery, virtual tile signatures, hardware facts, quantization formats and scheme contracts) skip them, and a matrix-product test case cannot name one. After placement, Merlin binds a top-level elementwise `linalg.generic` whose body is an `arith` or `math` function of its input element alone to a table-defined map of the selected design when the generic's types are the map's and its results over every 16-bit input word hash to the declared `table_sha256`; the reference then evaluates the bound tile with those words. Lowering a map to a device is the target compiler's.

## Scaled matrix tiles

A matrix mapping whose reduction policy has a `scale` record with `operands` also admits a scaled tile, `merlin_iface.scaled_tile(lhs, lhs_scale, rhs, rhs_scale[, bias]) -> output`. `lhs` and `rhs` are the mapping's operand tiles and `output` its readout; the mapping must be a `matmul` with `transpose_weights`. `scale.operands.lhs` and `scale.operands.rhs` each name a scale `format` from `NUMERICS.formats`, a `codec` (`E8M0` with its `bias`, or `exponent` for a signed integer exponent stored as is), and the integer `elements` of the trailing operand block one scale covers, which fixes the scale's shape as for `scaled_fp8_quantize` (the whole tile gives `[1, 1]`; one weight row gives `[n, 1]`). `bias` is optional, of the readout's element type and shape `[n]`.

The reference evaluates the tile's readout on the codes, then restores each element by 2^(lhs exponent + rhs exponent of its output column). Each decoded exponent must lie in `scale.exponent` and each sum in `scale.sum`, an E8M0 code 255 is refused, and the restored value must be finite normal or zero (`restored_domain`). A bias is supported only with `scale.bias` `after_output_cast` and `scale.bias_add` `binary32_nearest_even`: the restored BF16 value and the BF16 bias are added in binary32 and rounded to nearest even BF16. A design declares that rule because its source adds the bias with round to nearest even; a device lowering of the tile must add it the same way, so a truncating add does not implement this contract. A readout other than BF16 is refused.

## Inspect and generate a test

```sh
merlin design inspect examples/designs/gemmini/spec
merlin design generate examples/designs/gemmini/spec \
  --case three_panels --out out/scratch/design-tests/gemmini/three-panels
```

The standalone entry `python -m merlin.contracts` accepts the same subcommands without loading the other Merlin tools.

The Gemmini example multiplies `16x48` and `48x16` signed-byte matrices. Its mapping selects 16-element reduction panels. The reference evaluates the declared 20-bit MAC and 32-bit accumulator equations. Before emitting a test, the generator checks input bounds, proves that the selected bounds prevent partial-sum overflow, and compares the reference output with the mathematical matrix product for those concrete inputs. It also checks a minimum allocation of two operand tiles and one result tile against the declared memories. This minimum check does not prove a complete schedule, buffering policy or bank-conflict freedom.

The output is `program.mlir` plus `test.json`. MLIR uses an explicit signed extension before multiplication and accumulation. The test record contains deterministic inputs, exact expected outputs, the case requirements, and source identities. It records device execution as not checked. Reference outputs belong in the evaluator's inputs when this is connected to an agent experiment.

The Gemmini description additionally includes a partial-tile case and the original `64x128` by `128x64` matrix requirement. Whole-model quality policies remain separate from the exact integer checks on these matrix cases. Dataset and checkpoint identities must be fixed before whole-model qualification.

## Current scope

| Consumer | Gemmini | Atlas | MX-Gemmini |
| --- | --- | --- | --- |
| Four-view loading and validation | Supported | Supported | Supported |
| Instruction/payload records | 27 instructions | 99 instructions | 42 instructions |
| Raw bounded integer matrix tests | Supported | Not applicable | Not applicable |
| Floating-point tile checks | — | Ordered E4M3FN to BF16 on MXU1 | Block-scaled E4M3FN, packed FP4 and FP6 LUT to BF16 |
| Dispatch analysis | Bounded product, epilogue and tile-reuse candidates | Bound MXU1 tiles and partial retention | Bound MX tiles and FP8 shared-weight retention |
| Device compilation and execution | Selected raw integer tiles and product cases | MXU1 floating tile witnesses on CIRCT Arc | Block-scaled floating tile witnesses on Rocket Verilator |

MX-Gemmini separates floating-point precision from packed storage and host-visible allocation rows. Its source tiling bound budgets 64 BF16 results per accumulator allocation row in the selected 16-lane profile. Unknown bank geometry and weight-slot counts are recorded as `None`. The typed packed mapping checks the matrix storage and per-half scale and codebook capacity for multi-block reductions. The Rocket witnesses in [Notebook 02b](../examples/tutorials/02b-dispatch-and-native-validation.ipynb) show complete K64 reductions with block-major scales and one FP6 codebook per row or column pair.

The standalone test runs Python with `-I -S` to load Gemmini's authored spec and the other two portable descriptions, generate a Gemmini integer test, and round-trip a snapshot.

Instruction effects, aliasing, lifetimes and numerical equivalence must be bound and checked before these descriptions can justify fusion. A description's presence or a successful encoding check does not establish those properties. Unresolved requirements stay in their owning views, and unsupported numerical execution raises an error.


## Compare a spec with elaborated RTL

`merlin circt extract` writes facts and their supporting CIRCT operations and RTL locations. Then run
`merlin circt coverage FACTS_DIR --design SPEC --cca-target CCA_JSON --out coverage.json`.
The report records checked spec values, values that lack RTL corroboration, and extracted storage, compute, and packed-input observations that could be bound in the spec. [RTL walkthrough](../examples/tutorials/02a-rtl-and-numerical-validation.ipynb)

## Export a portable snapshot

Generate a Gemmini snapshot from its standalone authored files. The export saves the compiler views and their source hashes under the selected output directory.

```sh
SPEC=examples/designs/gemmini/spec
OUT=out/scratch/authored-gemmini
merlin design export "$SPEC" --out "$OUT/spec"
merlin design machine "$OUT/spec" --out "$OUT/machine"
merlin design generate "$OUT/spec" --case declared_workload --out "$OUT/reference"
merlin oot new "$OUT/oot" --target gemmini --flavor xdsl --levels tile,isa --design "$OUT/spec"
```

Notebook 02 runs this export and replays the generated tests. Gemmini derives geometry, instruction records, the raw integer equations and workload inputs from the files in `spec/`. The standalone matrix case uses SHAKE256 inputs and checks the result against an independent mathematical product. The partial tile and three-panel cases use fixed seeds.


Gemmini's extended numerical and software views bind accumulator exits to ISA fields and workload regression policies. The runnable commands for machine dialect generation, PyTorch capture, ATen coverage, dispatch analysis and regression are in [Deriving compiler artifacts](design-derivation.md).
