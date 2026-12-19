# Project README

This project explores an INT8 multiply-accumulate instruction for a
DeiT-Tiny-shaped workload on a bare-metal RV64IMC processor.

## What is included

- **C workload and tests:** Bare-metal C tests cover the custom instruction,
  small matrix multiplication, a synthetic `197 x 192 x 192` projection, and a
  three-head pre-softmax attention Q.K^T operator. The exported checkpoint
  query projection and one complete checkpoint-backed Transformer block have
  B1/X1/X2 Spike tests. Full DeiT-Tiny inference is not implemented.
- **Quantization script:** `scripts/export_deit_tiny_w8a8.py` exports a
  checkpoint-backed query, key, value, or attention output projection. These are separate
  fixtures; it does not convert the full model for bare-metal inference.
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
- **Presentation:** An 8-slide, 5–6 minute draft with speaker notes is in
  [FINAL_PRESENTATION.pptx](FINAL_PRESENTATION.pptx), with its editable content
  in [FINAL_PRESENTATION.md](FINAL_PRESENTATION.md). Add presenter/team details
  and review the stated limitations before presenting; the measured results
  are synthetic kernels, not full-model inference. Paired synthesis reports
  are exploratory and do not establish validated hardware cost.
- **Final report:** [FINAL_REPORT.md](FINAL_REPORT.md) is an evidence-based
  working draft; [FINAL_REPORT.pdf](FINAL_REPORT.pdf) is an eight-page rendering.
  The paired area/timing reports still need validation; team details remain
  missing.

After editing the report Markdown, regenerate its PDF in Linux or WSL with:

```sh
.venv/bin/python -m pip install -r scripts/requirements-report.txt
.venv/bin/python scripts/render_final_report.py
```

WeasyPrint also requires its system rendering libraries; see its installation
documentation if they are missing.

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
export WALLY="$(wslpath 'C:\Users\lwtb0\Documents\cvw')"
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

## Final evaluation: EDA scope and Docker

The course project requires a representative CV-Wally kernel evaluation and
hardware area/resource estimation using Design Compiler or RTL Architect. It
does not require synthesizing the entire full-featured RV64GC core. The guide's
minimum evaluation coverage is one microbenchmark, two major model operators,
and either full-model inference or one complete Transformer/CNN block.
Full-model inference is strongly preferred, but the complete-block option
keeps the scope bounded. The full-shape projection and attention Q.K^T have
synthetic Wally cycle results, and one complete block has Spike results.
Full-model inference and complete-block Wally cycles remain unmeasured. The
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