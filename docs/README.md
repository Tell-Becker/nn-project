# Project README

This project explores an INT8 multiply-accumulate instruction for a
DeiT-Tiny-shaped workload on a bare-metal RV64IMC processor.

## What is included

- **C workload and tests:** Bare-metal C tests cover the custom instruction,
  small matrix multiplication, a synthetic `197 x 192 x 192` projection, and a
  three-head pre-softmax attention Q.K^T operator. The exported checkpoint
  query projection, complete Transformer block, and complete checkpoint-backed
  model fixture have B1/X1/X2 Spike tests.
- **Quantization script:** `scripts/export_deit_tiny_w8a8.py` exports a
  checkpoint-backed query, key, value, or attention output projection. These are separate
  fixtures; the full-model bring-up scripts combine these with the remaining
  checkpoint parameters.
- **Custom instruction:** `spike/xqmac8.cc` implements Xqmac8 in Spike. The
  instruction adds eight signed INT8 products to a 64-bit accumulator.
- **CV-Wally RTL:** `rtl/cvw-xqmac8.patch` packages the RTL, Wally instruction
  tests, and benchmark configuration against a pinned upstream revision; see
  `rtl/README.md` for application instructions.
- **Requantization instruction:** the same Spike extension implements
  Xrequant8's fixed-point rounding, zero-point addition, and signed INT8
  saturation. CV-Wally RTL support is implemented and functionally tested;
  a synthetic quantized projection now uses it, with X1/X2 Spike instruction
  counts and Wally cycle measurements.
- **Verification:** Host reference, Spike instruction, matrix, and projection
  tests are in `src/test_mac/`.
- **Benchmark:** `scripts/profile_projection.py` profiles the projection
  kernel in Spike. It counts instructions, not cycles, and is not a full-model
  benchmark.
- **Results:** [RESULTS_GUIDE.md](RESULTS_GUIDE.md) summarizes the measured
  results and their limitations. The final report and presentation are not
  included in the repository. Paired synthesis reports are exploratory and do not
  establish validated hardware cost.

## Run the tests and benchmark

Run these commands from the repository root in Linux or WSL with GNU Make,
the RISC-V bare-metal toolchain, Spike, and Python 3 installed:

```sh
make -C src/test_mac xqmac8-host-test
bash scripts/build_spike_xqmac8.sh
make -C src/test_mac xqmac8-spike-test
make -C src/test_mac xrequant8-host-test
make -C src/test_mac xrequant8-spike-test
make -C src/test_mac xqmac8-matrix-test
make -C src/test_mac projection-test
make -C src/test_mac profile-projection
```

The Spike extension build script expects a configured Spike source/build tree
at `$HOME/riscv/riscv-isa-sim` by default. Set `SPIKE_SRC` if it is elsewhere.
The RISC-V toolchain commands (`riscv64-unknown-elf-gcc`, `objdump`, and `nm`)
must also be available on `PATH` or in `$HOME/riscv/bin`.

To run the quantization tests and export the query-projection fixture:

```sh
python3 -m pip install -r scripts/requirements-model-export.txt
python3 scripts/test_deit_tiny_quantization.py
python3 scripts/export_deit_tiny_w8a8.py \
  --revision b3428f18dcc7b543470d07f14b4a4157815d1880 \
  --output build/deit_tiny_layer0_query_w8a8.npz
```

The export now also writes:

- `requant_multipliers` as signed INT32 values, one per output channel
- `requant_shifts` as values from 0 through 31
- JSON metadata for both arrays and the resolved immutable checkpoint revision

These parameters correspond to `Xrequant8`'s fixed-point scale. They are
generated from the checkpoint-backed activation and per-channel weight scales.
The default synthetic calibration run is a numerical bring-up fixture, not a
representative accuracy result.

## CV-Wally Xqmac8 test

Apply the patch described in `rtl/README.md` to a separate CV-Wally checkout
to obtain the RTL integration and Verilator functional test.
From that checkout, build and run the test with Wally's `bin` directory before
the RISC-V toolchain on `PATH`:

```sh
export WALLY=/path/to/cvw RISCV=/path/to/riscv
export PATH="$WALLY/bin:$RISCV/bin:$PATH"
make -C examples/C/xqmac8
wsim rv64gc --elf "$WALLY/examples/C/xqmac8/xqmac8" --sim verilator
```

The test covers Xqmac8 directed, randomized, chained, ALU-dependency, and
load-dependency cases, and Xrequant8 rounding, saturation, randomized, ALU-
dependency, and load-dependency cases. A separate `projection-cycles` target
runs a synthetic 16-token projection slice with both scalar and Xqmac8 kernels,
checks all outputs, and reports `mcycle` counts:

```sh
make -C examples/C/xqmac8 projection-cycles
wsim rv64gc --elf "$WALLY/examples/C/xqmac8/projection_cycles" --sim verilator
```

The measured slice used 5,437,527 scalar cycles and 642,929 Xqmac8 cycles
(about 8.46x fewer). This is not a full 197-token projection, model inference,
or physical hardware result.

For the full synthetic `197 x 192 x 192` projection, run the B1 and X1 cycle
benchmarks with the no-cache, single-cycle-memory Wally derivative:

```sh
export WALLY=/path/to/cvw
export RISCV="$HOME/riscv"
# The runner prepends WALLY/bin and RISCV/bin; unset any stale root override.
unset VERILATOR_ROOT
bash scripts/run_wally_projection.sh
```

The script builds separate benchmark ELFs, then runs each through Verilator.
It saves UART output under `build/wally-projection/` and fails unless each
variant reports a passing projection and kernel cycle count. The benchmark
checks every output against the scalar reference and times only the matrix
kernel. This is a synthetic single-operator measurement, not full DeiT-Tiny
inference or an area/timing result. The Wally derivative retains M/C, disables
F/D/A and caches, and uses the base synchronous memory without extra wait states
or bursts. It inherits additional features from RV64GC and is not an exact
minimal RV64IMC hardware configuration. Use the same derivative, memory
configuration, and simulator settings for both variants when comparing their
counts; this configuration is not a full RV64GC area/timing estimate.

To measure cycles and retired instructions in the same Wally run, use
`bash scripts/run_wally_projection.sh projection-cpi`. It builds separate B1
and X1 binaries and checks for nonzero retired counts. Divide each reported
cycle count by its retired-instruction count for CPI. Counter and call
instructions add a small amount of measurement-boundary overhead.

For the cache-size exploration, run the following with the same `WALLY` and
`RISCV` variables:

```sh
python3 scripts/run_wally_cache_study.py projection
python3 scripts/run_wally_cache_study.py attention-qk
```

Each command creates two explicitly named derivative configuration files in
the Wally checkout, refusing to overwrite different existing configurations.
It runs the same Xqmac8 ELF with 1 KiB and 4 KiB direct-mapped D-caches and
checks the complete output and retired counts. Results and UART logs go under
`build/wally-cache-study/`. The experiments use 16-token synthetic slices;
setup and attention K transposition are outside timing. Cache area and
full-model speedup have not been measured.

The second operator has Spike correctness and instruction-count results:

```sh
make -C src/test_mac attention-qk-test
make -C src/test_mac profile-attention-qk
```

It computes `3 x (197 x 64 by 64 x 197)` attention scores using generated
inputs. B0/B1/X1 Spike profiles and B1/X1 Wally cycle measurements are in
`docs/EXPERIMENTS.md`. In an environment with Verilator, rerun the cycle
comparison with `bash scripts/run_wally_projection.sh attention-qk`. Timing
excludes K transposition, which can cost time in real inference. This covers
only Q.K^T, not score scaling, softmax, or a complete attention block.

For the synthetic INT8-output projection comparing scalar requantization (X1)
with Xrequant8 (X2):

```sh
make -C src/test_mac quantized-projection-test profile-quantized-projection
bash scripts/run_wally_projection.sh quantized
```

The Spike and Wally results are in `docs/EXPERIMENTS.md`. This is not the
checkpoint fixture; parameter preparation is outside the measured kernel.

For the checkpoint-backed layer-0 query fixture, first export the fixture as
described above, then run:

```sh
make -C src/test_mac checkpoint-query-test profile-checkpoint-query
bash scripts/run_wally_projection.sh checkpoint-query
```

The generator uses the project `.venv` when present; override `PYTHON` for
another Python with NumPy. It derives and checks the INT8 output reference,
then builds B1/X1/X2. All three Wally runs passed; X2 used 11.13x fewer kernel
cycles than B1. Output calibration uses the same fixture's float query
output, and the default fixture uses synthetic images, so this is not a
representative accuracy or full-inference result. Generated checkpoint-derived
files remain in ignored `build/`; review the checkpoint license before sharing.

To export the key, value, and output projections using the same default
synthetic calibration images and checkpoint revision as the query fixture:

```sh
REV=b3428f18dcc7b543470d07f14b4a4157815d1880
for projection in key value; do
  .venv/bin/python scripts/export_deit_tiny_w8a8.py \
    --projection "$projection" --revision "$REV"
  make -C src/test_mac checkpoint-query-test \
    QUERY_DIR="../../build/${projection}-projection" \
    QUERY_FIXTURE="../../build/deit_tiny_layer0_${projection}_w8a8.npz"
done
.venv/bin/python scripts/export_deit_tiny_w8a8.py \
  --projection attention_output --revision "$REV"
```

Each key/value Spike test runs B1/X1/X2 and verifies every INT8 output. To
run the connected attention computation through its output projection:

```sh
make -C src/test_mac checkpoint-attention-test \
  profile-checkpoint-attention profile-checkpoint-softmax \
  profile-checkpoint-output
```

This checks all projection outputs, scores, integer softmax weights, and
weighted V context, context conversion, and the checkpoint attention output
projection against NumPy references. It includes runtime key/value packing
and zero-point corrections. Softmax uses row-scaled INT8 relative weights
and an offline-generated exponential lookup table. The output projection
uses the checkpoint's calibrated input scale. Residuals, normalization, and
the MLP remain outside this program. Inputs and calibration are synthetic;
no Wally cycle comparison has been measured for this connected computation.

### Complete checkpoint-backed Transformer block

After exporting all four projection fixtures above, export the matching block
captures and run the complete block in Spike:

```sh
.venv/bin/python scripts/export_deit_tiny_block.py \
  --revision b3428f18dcc7b543470d07f14b4a4157815d1880
make -C src/test_mac checkpoint-block-test
```

For an instruction breakdown of the B1 and X2 block, run
`make -C src/test_mac profile-checkpoint-block-stages`. Each measured stage
includes small counter-boundary overhead. The counts are Spike instructions,
not Wally cycles.

The generator checks checkpoint, revision, preprocessing, and image hashes
against the projection fixtures. The block starts from a captured block input,
then executes both integer LayerNorms, Q/K/V attention, both residuals, and the
two MLP projections with integer GELU. B1, X1, and X2 match the generated
integer reference at every stage. Their Spike `minstret` counts around the
complete computation are 736,236,086, 97,755,766, and 93,297,869 respectively;
these are instructions, not Wally cycles. The fixture uses synthetic images
and calibrates on the evaluation data. It is not a classification-accuracy
measurement or full-model inference. Generated files and the optional
validation log remain under ignored `build/checkpoint-block/`.

### Preparing another encoder layer

The exporters also accept `--layer` for independent bring-up of other encoder
layers. The default remains layer 0. For example, the following uses one
synthetic calibration image and keeps the new outputs separate:

```sh
revision=b3428f18dcc7b543470d07f14b4a4157815d1880
for projection in query key value attention_output; do
  .venv/bin/python scripts/export_deit_tiny_w8a8.py --revision "$revision" \
    --layer 1 --projection "$projection" --synthetic-images 1 \
    --output "build/full-model-bringup/layer1_${projection}.npz"
done
.venv/bin/python scripts/export_deit_tiny_block.py --revision "$revision" \
  --layer 1 --synthetic-images 1 --output build/full-model-bringup/layer1_block.npz
make -C src/test_mac checkpoint-block-test \
  BLOCK_DIR=../../build/full-model-bringup/layer1-run \
  BLOCK_FIXTURE=../../build/full-model-bringup/layer1_block.npz \
  ATTENTION_QUERY_FIXTURE=../../build/full-model-bringup/layer1_query.npz \
  ATTENTION_KEY_FIXTURE=../../build/full-model-bringup/layer1_key.npz \
  ATTENTION_VALUE_FIXTURE=../../build/full-model-bringup/layer1_value.npz \
  ATTENTION_OUTPUT_FIXTURE=../../build/full-model-bringup/layer1_attention_output.npz
```

Fixture preparation rejects projections from another layer. This independent
layer-1 test starts from a captured float-model input, not a model chain.

To check a two-block integer-reference chain, export matching layer-0 fixtures
with the same revision, seed, and image count, then build both blocks in
separate directories:

```sh
for projection in query key value attention_output; do
  .venv/bin/python scripts/export_deit_tiny_w8a8.py --revision "$revision" \
    --layer 0 --projection "$projection" --synthetic-images 1 \
    --output "build/full-model-bringup/chain_layer0_${projection}.npz"
done
.venv/bin/python scripts/export_deit_tiny_block.py --revision "$revision" \
  --layer 0 --synthetic-images 1 --output build/full-model-bringup/chain_layer0_block.npz
make -C src/test_mac checkpoint-block-test \
  BLOCK_DIR=../../build/full-model-bringup/chain-layer0 \
  BLOCK_FIXTURE=../../build/full-model-bringup/chain_layer0_block.npz \
  ATTENTION_QUERY_FIXTURE=../../build/full-model-bringup/chain_layer0_query.npz \
  ATTENTION_KEY_FIXTURE=../../build/full-model-bringup/chain_layer0_key.npz \
  ATTENTION_VALUE_FIXTURE=../../build/full-model-bringup/chain_layer0_value.npz \
  ATTENTION_OUTPUT_FIXTURE=../../build/full-model-bringup/chain_layer0_attention_output.npz
make -C src/test_mac checkpoint-block-test \
  BLOCK_DIR=../../build/full-model-bringup/chain-layer1 \
  BLOCK_FIXTURE=../../build/full-model-bringup/layer1_block.npz \
  BLOCK_PREVIOUS_OUTPUT=../../build/full-model-bringup/chain-layer0/block_output.npz \
  ATTENTION_QUERY_FIXTURE=../../build/full-model-bringup/layer1_query.npz \
  ATTENTION_KEY_FIXTURE=../../build/full-model-bringup/layer1_key.npz \
  ATTENTION_VALUE_FIXTURE=../../build/full-model-bringup/layer1_value.npz \
  ATTENTION_OUTPUT_FIXTURE=../../build/full-model-bringup/layer1_attention_output.npz
```

Fixture preparation requantizes the first output to the next layer's input
scale and checks checkpoint, image, preprocessing, and layer identity. B1,
X1, and X2 are checked against the generated reference for each block.

This is not one running two-block executable: the transfer and requantization
occur offline between separately run fixtures. Neither test runs full
inference, and the same image is used for calibration and evaluation.

### Full-model Spike fixture

The full-model fixture runs integer patch embedding, all 12 Transformer
blocks, final LayerNorm, and the 1,000-class classifier in one RV64 program.
Each layer is checked against an independently generated integer reference.
Image preprocessing, calibration, and INT8 patch generation are performed on
the host. The generated binary embeds one evaluation image and is not a
general-purpose dynamic-image inference binary.

With the checkpoint and tools installed, run from the project root:

```sh
.venv/bin/python scripts/run_encoder_bringup.py --output-dir build/encoder-captures
.venv/bin/python scripts/run_full_model_bringup.py \
  --captures-dir build/encoder-captures --output-dir build/full-model
make -C src/test_mac checkpoint-model-test \
  ENCODER_DIR=../../build/full-model ENCODER_BUILD_DIR=../../build/full-model/b1 \
  ENCODER_DEFINES=-DUSE_SCALAR_MAC
make -C src/test_mac checkpoint-model-test \
  ENCODER_DIR=../../build/full-model ENCODER_BUILD_DIR=../../build/full-model/x1 \
  ENCODER_DEFINES=
```

The Python commands require new output directories and default to one
synthetic calibration image. To use image files, pass the same repeated
`--image path` options to both commands. The first calibration image is also
the evaluation image; this is not held-out accuracy. Keep build directories
separate for each compiler variant so Make cannot reuse objects built with
different flags.

For the default image, B1/X1/X2 retired 9,051,399,371 / 1,207,189,925 /
1,149,291,148 instructions and matched the integer reference. All selected
class 549, as did the float checkpoint. Mean absolute logit error was
0.096870. The counter regions exclude preprocessing, fixture generation,
validation, argmax, and printing; no full-model Wally cycles were measured.
The encoder reuses one scratch workspace across sequential layers; it is not
reentrant and concurrent invocations must not share it. For the held-out X2
fixture, `riscv64-unknown-elf-size` reports 1,533,672 BSS bytes, down from
17,142,496 before sharing. Text, data and BSS total 8,190,672 bytes (text
includes read-only weights, image data and expected results). These static
section totals exclude stack, linker gaps, debug sections and host memory.
The original same-data instruction counts above predate workspace sharing.

To keep evaluation separate, use identical split options on both Python
commands, for example:

```sh
.venv/bin/python scripts/run_encoder_bringup.py \
  --synthetic-images 2 --seed 20261017 --evaluation-seed 20261099 \
  --output-dir build/encoder-heldout
.venv/bin/python scripts/run_full_model_bringup.py \
  --synthetic-images 2 --seed 20261017 --evaluation-seed 20261099 \
  --captures-dir build/encoder-heldout --output-dir build/model-heldout
```

Alternatively, pass calibration images with repeated `--image` options and
one distinct `--evaluation-image` to both commands. Duplicate decoded image
pixels are rejected. Calibration captures determine the activation scales;
the separate image is used only for evaluation. This remains an image-specific
fixture, and a single synthetic evaluation image is not dataset accuracy.

For several distinct held-out inputs, the batch runner generates and checks
one X2 model fixture per image and writes per-case logs and `summary.json`:

```sh
.venv/bin/python scripts/run_full_model_evaluation.py \
  --output-dir build/model-evaluation --synthetic-images 2 --seed 20261017 \
  --evaluation-seed 20261100 --evaluation-seed 20261101
```

For image files, use repeated `--image` calibration paths and repeated
`--evaluation-image` paths instead. Evaluation pixels must differ from every
calibration and other evaluation image. This is still one separately generated
binary per evaluation image, not a dynamic-image runtime. Float/integer top-1
agreement without ground-truth labels is not classification accuracy.
The generated `model_head_summary.json` also includes pre-clamp saturation
counts and host-only float-head comparisons on the integer encoder output.
These diagnostics help localize numerical differences and do not alter the
bare-metal model or its instruction counts.

To inspect encoder drift after generating a full-model fixture, run:

```sh
.venv/bin/python scripts/analyze_encoder_drift.py \
  --model-dir build/model-heldout --output build/model-heldout-drift.json \
  --synthetic-images 2 --seed 20261017 --evaluation-seed 20261099
```

Use the same image and calibration arguments that generated the fixture.
The host-side diagnostic checks fixture provenance and float replay, then
compares each dequantized integer boundary with the float checkpoint. It also
replaces each individual layer with its float version on the same integer
input, requantizes its output, and runs the remaining layers in float.
The hybrid results are neither bare-metal performance nor accuracy.

### Evaluate labeled images

For a labeled evaluation, create a local JSON manifest such as:

```json
[
  {"image": "evaluation/cat.jpg", "label": 281},
  {"image": "evaluation/dog.jpg", "label": 207}
]
```

Paths are relative to the manifest. Labels must be ground-truth ImageNet-1K
class indices 0--999 in the checkpoint's class order, not arbitrary dataset
IDs or model predictions. Do not use the example labels for different images.
Use calibration images distinct from the evaluation images:

```sh
.venv/bin/python scripts/run_full_model_evaluation.py \
  --output-dir build/labeled-evaluation \
  --image /path/to/calibration1.jpg --image /path/to/calibration2.jpg \
  --evaluation-manifest /path/to/labels.json
```

The runner rejects duplicate decoded images across calibration and evaluation
or within evaluation. It builds and checks an X2 Spike fixture for each image
and records integer and float correct counts and top-1 accuracies in
`summary.json`. These accuracies describe only the supplied correctly labeled
images; a small or unrepresentative set does not establish general model
accuracy. Each case embeds a single image and excludes host-side preprocessing,
fixture generation, checking, argmax and printing from instruction counts.
Do not commit private image paths, datasets, or result summaries containing them.

## Final evaluation: EDA scope and Docker

The course project requires a representative CV-Wally kernel evaluation and
hardware area/resource estimation using Design Compiler or RTL Architect. It
does not require synthesizing the entire full-featured RV64GC core. The guide's
minimum evaluation coverage is one microbenchmark, two major model operators,
and either full-model inference or one complete Transformer/CNN block.
Full-model inference is strongly preferred, but the complete-block option
keeps the scope bounded. The full-shape projection and attention Q.K^T have
synthetic Wally cycle results; the full-model fixture has Spike results.
Full-model and complete-block Wally cycles remain unmeasured. The
separate 16-token cycle result is a smaller projection slice.

The workstation tutorial's Design Compiler example uses
`syn_sram_rv64gc_noAtomic`, not `syn_sram_rv64gc`. In this CVW derivation,
`noAtomic` also inherits `noPriv`, `noFPU`, and `noMulDiv`; it disables the M
extension as well as atomics. Therefore, label its results as a reduced-core
estimate, not as full RV64GC or as an exact RV64IMC baseline. For area overhead,
compare baseline and extended RTL using the same configuration and synthesis
settings. If using the reduced tutorial configuration, document its disabled
features and confirm it is acceptable for the course evaluation.

The failed full-core run used `syn_sram_rv64gc`, `MAXOPT=1`, and
`MAXCORES=8`. The workstation's OOM killer terminated it during retiming, so
it produced no final reports or mapped netlist. Do not repeat those settings
on the same shared host unchanged. In the CVW Makefile, `MAXOPT=1` enables
retiming and register optimization; `MAXOPT=0` uses the non-retiming
`compile_ultra` path. A lower-resource exploratory run can use
`MAXOPT=0 MAXCORES=1`, but its area/timing results are not directly comparable
to a retimed `MAXOPT=1` run. Record the exact configuration, options, target
frequency, and whether timing was met. Paired no-cache baseline and extended
`MAXOPT=0` runs have since produced exploratory reports; both missed timing
and their design-check warnings remain unresolved. See `docs/EXPERIMENTS.md`.

Docker is not part of synthesis or RTL Architect. The workstation tutorial
uses Docker only to cross-compile its `hello` example when the workstation
lacks a RISC-V GNU toolchain. If you already built the ELF with the WSL
toolchain, you can transfer it and skip Docker. This repository has no Docker
workflow, and not using Docker did not cause the synthesis OOM.

## Recorded instruction counts

The following results are for the synthetic projection kernel only. It
performs 7,262,208 multiply-accumulate operations. The profiler measures
instructions inside the matrix function; setup and output checking are not
included.

| Build | Dynamic instructions | Xqmac8 instructions |
|---|---:|---:|
| B0 (`-O0`) | 298,887,825 | 0 |
| B1 (`-O2`) | 51,101,613 | 0 |
| X1 (`-O2` with Xqmac8) | 5,712,813 | 907,776 |

X1 used about 8.95 times fewer instructions than B1 for this kernel. This is
not a cycle-speedup or full-model performance result. The inputs are synthetic.
The CV-Wally projection-slice cycle result is reported separately in
`docs/EXPERIMENTS.md`.