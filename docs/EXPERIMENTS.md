Experiments:
Running log of what has been run and what the results mean. Newest at the bottom.

B0 / B1 smoke test (Oct 6)

Small test program in src/test_mac, built for rv64imc_zicsr / lp64. B0 is -O0, B1 is -O2. Both run in Spike and print the same thing:

text
MAC result: -4
Dot product tests passed: boundary + 64 deterministic cases
Matrix multiply passed: 3 x 5 by 5 x 4

Only a sanity check of the dot product and a tiny matmul. Nothing here is DeiT-Tiny yet.

Xqmac8 C reference (Oct 12)

Plain C model of the instruction, run on the host. Eight signed bytes per operand, lane 0 in the low byte, sum added to a 64-bit accumulator that wraps.

sh
make -C src/test_mac xqmac8-host-test

Tests: 4 directed cases (all ones, mixed signs, -128 x -128 on every lane, accumulator wraparound) and 1000 random ones against a separate calculation. All passed.

This only tests the reference and the packing order.

Xqmac8 in Spike (Oct 15)

Spike extension for the custom-0 instruction, plus a RISC-V test that calls it through .insn and compares with scalar C.

sh
bash scripts/build_spike_xqmac8.sh
make -C src/test_mac xqmac8-spike-test

Same 4 directed cases, plus 512 random ones. All passed.

This shows the instruction does what the reference says in Spike. It says nothing about CV-Wally or cycles.

Xqmac8 in a tiny matrix kernel (Oct 15)

Added a 3 x 8 by 8 x 4 signed INT8 matrix-multiply test. The B0 and B1 builds
use ordinary C multiply-accumulate. The X1 build packs each row and column
into eight byte lanes and uses one Xqmac8 instruction per output. All three
builds use the same deterministic inputs and check every output against an
int64 reference.

sh
make -C src/test_mac xqmac8-matrix-test

This is a correctness integration test. The software packs values in the
kernel and the matrix is intentionally small, so it is not a performance
comparison or a representative model workload. Instruction profiling of a
larger kernel is still to be done.

Run on October 15, 2026: B0, B1, and X1 all passed with checksum `32584`.
The matching checksums are a convenient summary; each output was also checked
against the int64 reference.

Projection-shaped kernel profile (Oct 16)

The next step is a larger synthetic matrix workload shaped like a DeiT-Tiny
projection: 197 rows (tokens), 192 input features, and 192 output features.
That is 7,262,208 multiply-accumulate operations. These are deterministic
generated values, not weights or activations from a selected checkpoint.

The B0 and B1 scalar kernels and the X1 Xqmac8 kernel use the same pre-transposed
weight data. X1 reads groups of eight activation and weight bytes and executes
one Xqmac8 per group. Data generation, weight transposition, and reference
checking are outside the measured kernel. The test checks every output against
an int64 reference.

Run correctness tests with:

```sh
make -C src/test_mac projection-test
```

Collect function-local Spike instruction counts with:

```sh
make -C src/test_mac profile-projection
```

The profiler uses Spike's `-g` PC histogram and the function bounds and
disassembly from `nm` and `objdump`. Results are saved as JSON under `results/`.
This counts instructions, not cycles. The benchmark is only a shape-based
kernel experiment; it does not establish model accuracy or CV-Wally performance.

All three benchmark programs passed and produced the checksum `-10185794`.
The recorded function-local counts were:

| Build | Dynamic instructions | Xqmac8 instructions | Function bytes | MACs / instruction |
|---|---:|---:|---:|---:|
| B0 (`-O0`) | 298,887,825 | 0 | 268 | 0.02430 |
| B1 (`-O2`) | 51,101,613 | 0 | 106 | 0.14211 |
| X1 (`-O2`, Xqmac8) | 5,712,813 | 907,776 | 100 | 1.27121 |

For this kernel function, X1 used about 8.95 times fewer dynamic instructions
than B1 (about 88.8% fewer). This is not an 8.94x cycle speedup. The count is
limited to the matrix function; setup, transposition, reference calculation,
and output checking are excluded. The transposed weights are prepared before
the function, as if that layout conversion were done offline.

The tested shape is a provisional standard DeiT-Tiny projection shape only.
At the time these profiles were collected, no checkpoint had been selected and
the values were generated test data. A checkpoint-backed query projection
fixture is now the next model-specific step.

## Checkpoint-backed W8A8 projection fixture

The next planned model-specific step selects
`facebook/deit-tiny-patch16-224` (non-distilled) and exports the first
Transformer block's query projection. The exporter uses symmetric per-output
channel INT8 weights, asymmetric per-tensor signed INT8 activations, and INT32
accumulation with the activation zero-point correction applied.

Install the optional host export dependencies and run from the repository root:

```sh
python3 -m pip install -r scripts/requirements-model-export.txt
python3 scripts/test_deit_tiny_quantization.py
python3 scripts/export_deit_tiny_w8a8.py \
  --output build/deit_tiny_layer0_query_w8a8.npz
```

By default, four deterministic synthetic RGB images are passed through the
checkpoint and used to calibrate the selected operator. To use supplied images
instead, pass `--image path/to/image.jpg` once per image. The exporter records
the resolved immutable checkpoint revision, preprocessing configuration,
image hashes, quantization parameters, original float operator output, integer
accumulators, dequantized output, and max/mean absolute error in the NPZ fixture
and a JSON sidecar. Synthetic-image output is a numerical bring-up check only;
it is not evidence of model accuracy. Check the checkpoint's model card and
license before redistributing weights or derived artifacts.

This fixture covers one actual checkpoint-backed linear operator. Full-model
inference, representative-dataset calibration, fixed-point requantization
parameters for bare-metal deployment, and a complete-block golden comparison
remain future work.

Validation run on 2026-10-18:

- All 8 NumPy quantization/reference tests passed.
- Export completed for checkpoint revision
  `b3428f18dcc7b543470d07f14b4a4157815d1880`.
- The captured query projection had shape `197 x 192` with weights
  `192 x 192`; the NPZ arrays were checked for expected shapes and finite
  output values.
- Using four deterministic synthetic RGB calibration inputs, the first
  fixture's quantized projection output had maximum absolute error `0.065237`
  and mean absolute error `0.010757` versus the checkpoint's float projection.

This run validates exporter execution and the operator reference on a synthetic
bring-up fixture only. It does not establish representative-data calibration,
classification accuracy, full-model correctness, or suitability of the chosen
scales for bare-metal deployment. The generated NPZ and JSON files were kept
outside the repository and are not part of the source commit.

## Checkpoint fixture fixed-point update

The Python environment was created with `scripts/requirements-model-export.txt`,
and all 9 NumPy quantization tests pass.

The exporter resolved `facebook/deit-tiny-patch16-224` to immutable revision
`b3428f18dcc7b543470d07f14b4a4157815d1880`. The layer-0 query projection fixture
has shape `197 x 192` by `192 x 192`, uses four deterministic synthetic RGB
calibration inputs, and records a maximum absolute output error of `0.065237`
and mean absolute output error of `0.010757` versus the checkpoint operator.

The generated NPZ fixture also contains per-output fixed-point requantization
multipliers and shifts suitable for the `Xrequant8` contract. The fixture and
JSON sidecar are intentionally ignored by Git under `build/`.

## Xqmac8 in CV-Wally

Implemented Xqmac8 in a separate CV-Wally checkout. The current working
checkout is `/mnt/c/Users/lwtb0/Documents/cvw` (Windows:
`C:\Users\lwtb0\Documents\cvw`); an earlier verification was performed in
`/home/lwtb0/cvw`.
The instruction uses custom-0 opcode `0x0b`, `funct3=0`, and `funct7=0`, and is
enabled for RV64. It adds the signed dot product of eight packed INT8 lanes to
the old `rd` value. The RTL includes the accumulator read port and forwarding
and hazard handling required because `rd` is both an input and the destination.

The Wally C test covers 4 directed, 512 randomized, and 16 chained cases, plus
accumulator dependencies from an ALU instruction and a load. The Verilator
simulation reported:

```text
Xqmac8 passed: 4 directed, 512 randomized, and 16 chained cases
```

Validation commands, run from the Wally checkout with Wally's `bin` directory
before the RISC-V toolchain on `PATH`:

```sh
export WALLY=/mnt/c/Users/lwtb0/Documents/cvw RISCV=/home/lwtb0/riscv
export PATH="$WALLY/bin:$RISCV/bin:$PATH"
make -C examples/C/xqmac8
wsim rv64gc --elf "$WALLY/examples/C/xqmac8/xqmac8" --sim verilator
```

The full Verilator design rebuilt successfully after the final RTL refinement,
and the functional test passed. This validates instruction execution and
pipeline dependencies only; a DeiT-shaped kernel, cycle counts, synthesis
area, and timing remain unmeasured.

## Xqmac8 projection slice and cycle measurement

Added `examples/C/xqmac8/projection_cycles.c` to the CV-Wally checkout. It
runs a deterministic synthetic 16-token slice of a DeiT-Tiny-shaped projection
(192 input and 192 output features) using both scalar INT8 MACs and Xqmac8.
Data preparation is outside the timed regions. The program compares every
output between the two kernels and reads `mcycle` around each kernel.

Build and run from the Wally checkout:

```sh
export WALLY=/mnt/c/Users/lwtb0/Documents/cvw RISCV=/home/lwtb0/riscv
export PATH="$WALLY/bin:$RISCV/bin:$PATH"
make -C examples/C/xqmac8 projection-cycles
wsim rv64gc --elf "$WALLY/examples/C/xqmac8/projection_cycles" --sim verilator
```

Validation on 2026-12-07:

```text
Projection slice passed: 16 x 192 by 192 x 192; 589824 MACs; checksum -2561507
Cycle counts: scalar=5437527 Xqmac8=642929
```

For this synthetic slice, Xqmac8 used about 8.46 times fewer cycles than the
scalar kernel. This is a CV-Wally Verilator cycle-count result for the measured
kernel only—not a full 197-token projection, model inference, hardware timing,
or area result. Xrequant8's software/Spike contract and CV-Wally RTL
implementation are described below; quantized-kernel integration remains
outstanding.

## Xrequant8 software and Spike contract

Defined Xrequant8 as an RV64 custom-0 R-type instruction with opcode `0x0b`,
`funct3=0`, and `funct7=1`. `rs1` is a signed INT32 accumulator. `rs2` packs a
signed INT32 multiplier in bits 31:0, shift 0..31 in bits 36:32, and signed
INT8 output zero point in bits 44:37; bits 63:45 are reserved zero. The
instruction multiplies the accumulator by the multiplier, rounds the signed
product divided by `2^shift` to nearest with ties away from zero, adds the zero
point, clamps to [-128, 127], and sign-extends the result to XLEN.

The shared C reference implements the contract, and the Spike extension
executes and disassembles Xrequant8. The host test passed 10 directed and 1000
random cases; Spike passed 10 directed and 512 random cases, including rounding
ties, shift boundaries, zero-point adjustment, saturation, and signed result
extension. Xqmac8 regression tests passed in the same runs.

Run the tests from the project root:

```sh
make -C src/test_mac xrequant8-host-test
bash scripts/build_spike_xqmac8.sh
make -C src/test_mac xrequant8-spike-test
```

The instruction semantics and encoding are now selected for this project;
the CV-Wally implementation and functional tests are recorded in the next
section. Checkpoint-kernel integration and cycle comparison remain to be done.

## Xrequant8 in CV-Wally RTL

Implemented the selected Xrequant8 encoding and semantics in the separate
CV-Wally checkout at `C:\Users\lwtb0\Documents\cvw`. The controller decodes
custom-0 opcode `0x0b`, `funct3=0`, `funct7=1` for RV64. The datapath takes the
signed INT32 accumulator from `rs1` and the packed multiplier, shift, and
zero-point from `rs2`; it rounds ties away from zero, adds the zero point,
saturates to signed INT8, and sign-extends the result. Existing `rs1`/`rs2`
forwarding and load-use stall logic handles both sources.

Extended `examples/C/xqmac8/xqmac8.c` with 10 directed and 512 randomized
Xrequant8 cases, including exact positive/negative half-way rounding, shift
zero and maximum shift, lower/upper saturation, and zero-point-induced
saturation. It also checks forwarding after an ALU producer and a load.
The Verilator simulation passed both Xqmac8 regression checks and Xrequant8:

```text
Xqmac8 and Xrequant8 passed: Xqmac8 4 directed, 512 random, 16 chained; Xrequant8 10 directed, 512 random
```

This verifies the RTL instruction and its dependencies, but does not yet
integrate Xrequant8 into a quantized projection or measure its cycle impact.