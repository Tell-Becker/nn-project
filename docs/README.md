# Project README

This project explores an INT8 multiply-accumulate instruction for a
DeiT-Tiny-shaped workload on a bare-metal RV64IMC processor.

## What is included

- **C workload and tests:** Bare-metal C tests cover the custom instruction,
  small matrix multiplication, and a synthetic `197 x 192 x 192` projection
  kernel. Full DeiT-Tiny inference is not implemented yet.
- **Quantization script:** `scripts/export_deit_tiny_w8a8.py` exports one
  checkpoint-backed query projection. It does not convert the full model for
  bare-metal inference.
- **Custom instruction:** `spike/xqmac8.cc` implements Xqmac8 in Spike. The
  instruction adds eight signed INT8 products to a 64-bit accumulator.
- **Requantization instruction:** the same Spike extension implements
  Xrequant8's fixed-point rounding, zero-point addition, and signed INT8
  saturation. CV-Wally RTL support is implemented and functionally tested;
  quantized-kernel integration remains outstanding.
- **Verification:** Host reference, Spike instruction, matrix, and projection
  tests are in `src/test_mac/`.
- **Benchmark:** `scripts/profile_projection.py` profiles the projection
  kernel in Spike. It counts instructions, not cycles, and is not a full-model
  benchmark.
- **Presentation:** A 5–6 minute slide presentation has not been added yet.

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

The Xqmac8 RTL integration and its Verilator functional test live in a
separate CV-Wally checkout; it does not need to be copied into this repository.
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