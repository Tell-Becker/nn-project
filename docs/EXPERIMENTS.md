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

## Full RV64GC synthesis attempt on ws22 (Dec 18)

The run used `syn_sram_rv64gc`, SAED32, a 1 GHz target, `MAXOPT=1`, and
`MAXCORES=8`. The log reached 70% of minimum-area retiming step 3, but the
process disappeared before the retiming step completed. The `reports` and
`mapped` directories were empty.

The ws22 kernel log records a global out-of-memory kill of the synthesis
process (`common_shell_ex`) at 10:22 on Dec 18, while it held about 73 GiB of
resident memory. This was a shared-host memory-pressure failure, not a Docker
or tool-startup failure. The run produced no completed area, timing, power, or
netlist result and must not be reported as a successful synthesis.

An earlier `syn_sram_rv64gc_noAtomic` run on ws41 did complete and produce
reports, but it was a reduced configuration, missed the 1 GHz target, and
reported unconnected signals/design-query warnings that still need review.
Treat it only as a preliminary estimate until those report issues and the
configuration's feature reductions are accounted for. Do not rerun the full
RV64GC retimed job unchanged on an oversubscribed host.

## Paired no-cache synthesis exploration on ws20 (Dec 18)

Ran separate baseline and extended `wallypipelinedcore` designs in Design
Compiler X-2025.06 with `nocache_sync1_rv64imc`, SAED32
`saed32psyn`, a 250 MHz constraint, `USESRAM=0`, `MAXOPT=0`,
`SAIFPOWER=0`, and `MAXCORES=1`. Both used the same isolated configuration
directory and synthesis scripts. The SAED32 flow selects Design Compiler
topographical mode. The configuration is derived from RV64GC and
is not an exact minimal RV64IMC configuration. The baseline uses the four IEU
files from upstream CV-Wally revision `d91e22fa4ed4c2442e4fc892b121c6050c62c5df`;
the extended tree differs in those four RTL files. A preflight compared the
hardware source file lists and contents and checked the synthesis scripts.

| Reported metric | Baseline | Extended |
|---|---:|---:|
| Total cell area | 1,608,732.817465 | 1,530,226.718818 |
| IEU hierarchical cell area | 86,291.2919 | 110,652.0107 |
| Target-predictor hierarchical cell area | 1,234,291.0232 | 1,143,068.0672 |
| Buffer/inverter cell area | 211,713.898150 | 110,623.038840 |
| Cell count | 554,983 | 483,336 |
| Worst reported slack | -35.460640 | -50.670879 |

Areas and slack are in the reports' library units; units have not yet been
independently verified. Extended total cell area is 4.88% lower, while its IEU
hierarchical area is 28.23% higher. These are exploratory whole-design and
hierarchical comparisons, not an isolated instruction cost: synthesis mapping
and optimization can change outside the IEU. The much lower buffer/inverter
area contributes to the total-area difference but does not establish its cause.
The target predictor accounts for 76.7% and 74.7% of the respective total
cell areas, and its reported area falls by 91,222.9560 library area units in
the extended run. Its change alone is larger than the overall area decrease;
these hierarchical quantities are not independent circuit experiments.
Both worst paths end in branch-predictor target memory, and both violate the
250 MHz constraint; neither run demonstrates operation at that frequency or
establishes a reliable maximum frequency.

Both `check_design` summaries report 7,360 unconnected ports, 1 non-driving
cell, and 4,489 cells tied to power or ground. Baseline and extended report
749 and 750 multi-pin same-cell nets respectively; baseline also reports six
unloaded nets. Comparing the complete warning text found 23 baseline-only and
18 extended-only warning occurrences, including generated module-name
differences and the baseline's six unloaded nets. Most warning text is shared,
but this does not establish that the warnings are harmless. Both
area reports list zero macros/black boxes; with `USESRAM=0`, behavioral
memories can contribute substantial standard-cell area. The area reports
also state that physical core area was not calculated because there were no
site rows. These limitations prevent a validated overhead or
performance-per-area claim.

The workstation report directories are
`$HOME/cvw-baseline.SDBO8n/synthDC/runs/wallypipelinedcore_nocache_sync1_rv64imc_orig_saed32psynnm_250_MHz_2026-12-18-14-16__baseline250/reports`
and
`$HOME/cvw-retry-2343/cvw/synthDC/runs/wallypipelinedcore_nocache_sync1_rv64imc_orig_saed32psynnm_250_MHz_2026-12-18-15-14__extended250/reports`.
The corresponding logs are `$HOME/cvw-baseline-log.TbK2x8` and
`$HOME/cvw-extended-log.5FBNnZ`. Their completion and reports were inspected
on the workstation; the reported Git lookup failure reflects the source
copy's missing `.git` directory. The synthesis Makefile uses a `tee`
pipeline, so its status alone does not establish Design Compiler success.

## Predictor-disabled paired synthesis on ws20 (Dec 19)

Repeated the baseline and extended runs with the same synthesis settings and a
separate copy of the no-cache configuration with `BPRED_SUPPORTED=0`. The
run configuration files match, and both runs produced mapped netlists and
reports. The source preflight again found only the four intended IEU RTL
differences. The predictor-disabled configuration is different from the one
used for the existing Wally kernel cycle measurements, so these results must
not be combined with those cycles as a matched performance-per-area result.

| Reported metric | Baseline | Extended |
|---|---:|---:|
| Total cell area | 305,158.835095 | 330,534.350878 |
| IEU hierarchical cell area | 83,138.1273 | 108,575.4000 |
| Combinational area | 241,839.363767 | 266,593.243338 |
| Noncombinational area | 63,319.471328 | 63,941.107540 |
| Cell count | 108,973 | 117,874 |
| Worst reported slack | -17.402025 | -49.670113 |

The extended run reports 25,375.515783 more total cell area units, or 8.32%
above baseline, and its IEU reports 30.60% more area. These are exploratory
paired whole-design and hierarchy comparisons, not isolated instruction
costs. Area units have not been independently verified. Both exported SDC
files specify nanoseconds and a 4 ns clock period. Both runs violate
the 250 MHz constraint; the baseline critical path is from an IFU compressed
instruction register to `ieu/dp/IEUResultMReg`, while the extended path is
from `ieu/c/RdMReg` through `ForwardAE`, the forwarding mux and datapath logic
to `ieu/dp/IEUResultMReg`. The extended timing report shows increments of
16.292603 ns at `faemux/U5/Y` and 10.590553 ns at `ieu/dp/U536/Y`. The SDF
inverter cell arcs are much smaller: 0.005386/0.008947 ns and
0.013557/0.015296 ns respectively. The SDF reports 16.287216 ns and
10.576995 ns for the respective incoming interconnects; adding the
corresponding 0.005386 ns and 0.013557 ns cell arcs reproduces the reported
increments to rounding precision. These are interconnect-dominated estimates,
not anomalous inverter-cell delays; the routing assumptions still need review.
The extended log confirms topographical mode, not a completed place-and-route
measurement. The library lists wire-load defaults, but that alone does not
establish that those defaults were used in this run.
The mapped path does not identify a specific custom instruction by name.
This does not establish a maximum frequency or identify a specific
instruction as the cause.

Both `check_design` summaries report 6,899 unconnected ports, 1 non-driving
cell, 4,453 cells connected to power/ground, and 736 same-cell multi-pin nets.
A full text comparison found six warning occurrences unique to each report;
the differing warnings refer to generated module names with different numeric
suffixes. The matching counts do not validate the warnings, and neither run
mapped SRAM macros. Thus the results remain exploratory rather than validated
hardware overhead.

Some named port warnings have plausible RTL explanations: `ebu.sv` assigns
`HMASTLOCK` to zero and sets `HPROT[3:1]` to a constant. These source-level
constants do not by themselves validate the mapped outputs or explain all
6,899 warnings. Inspection of both core-only mapped Verilog files found
the EBU instance has `.HBURST()` and `.HMASTLOCK()` unconnected, and maps
constant bits of `HSIZE`, `HPROT`, and `HTRANS` to unconnected nets rather
than the corresponding core output bits. The observed standalone core
netlists therefore do not show these outputs being driven as the RTL
specifies. The synthesis script switches from the wrapper to the core before
exporting, so the mapped cores must not be treated as functionally validated.

On ws22, a baseline run with the wrapper diagnostic and the SAED32 environment
set completed without lines beginning with `Error:` in its log. It reproduced
the earlier baseline's 108,973 cells, 305,158.835095 total cell area, and
-17.402025 ns worst slack, and exported the wrapper netlist and reports. The
wrapper design check still reported 6,899 unconnected ports with the same
summary counts. Inspection of the baseline wrapper shows constant drivers for
the previously noted unconnected core outputs: `HMASTLOCK=0`, `HBURST=000`,
`HPROT[3:1]=001`, `HTRANS[0]=0`, and `HSIZE[2]=0`. The `HMASTLOCK` and
`HPROT[3:1]` values directly match the checked EBU RTL; these wrapper drivers explain the
specific observed core-export disconnects, not all 6,899 warnings. The
baseline wrapper reports 109,124 cells and 305,481.343837 total cell area;
this is not directly comparable with the core-only extended report.
The timing failure and remaining warnings still preclude a validated hardware
cost or maximum frequency.
The run directory is
`$HOME/cvw-baseline.SDBO8n/synthDC/runs/wallypipelinedcore_nocache_sync1_rv64imc_orig_saed32psynnm_250_MHz_2026-12-19-19-39__manualdiag-193939-1576145`.
An earlier wrapper diagnostic failed with `SAED32` unset and library-link
errors; its reports are invalid.

On ws22, the user ran the same wrapper diagnostic on the extended RTL with
the predictor-disabled configuration and the same nominal synthesis settings.
The log reached `Thank you...` and the summary showed no lines beginning
`Error:`. Its wrapper has the same constant drivers as the baseline for the
specific inspected bits: `HMASTLOCK=0`, `HBURST=000`, `HPROT[3:1]=001`,
`HTRANS[0]=0`, and `HSIZE[2]=0`. Its wrapper design-check summary also reports
6,899 unconnected ports, one non-driving cell, 4,453 power/ground-connected
cells and 736 same-cell multi-pin nets. This does not resolve the other
warnings or prove netlist equivalence.

The extended wrapper reports 117,967 cells and 330,728.771039 total cell area,
versus the baseline wrapper's 109,124 cells and 305,481.343837. The extended
wrapper report is 8.26% higher; this is a separate exploratory wrapper-to-wrapper
comparison, not the 8.32% core-only comparison above or a validated instruction
cost. The extended diagnostic's core report reproduced the earlier extended
report: 117,874 cells, 330,534.350878 total cell area, and -49.670113 ns
worst slack, on the same reported startpoint and endpoint.

A bounded Formality check compared this extended wrapper's captured RTL with
its own mapped wrapper, without synthesis guidance because the available SVF's
provenance was not established. The first attempt stopped during RTL
elaboration: five FMR_ELAB-147 warnings flagged potentially out-of-range
array indices. A second, provisional attempt downgraded those warnings
explicitly and reached verification, but timed out after ten minutes. Before
timeout it reported 9,679 matched compare points, 676 unmatched reference
registers, and two failing compare points at bits 62 and 63 of the MDU result
register. It also reported eight undriven reference nets and 1,652 undriven
implementation nets. The result is **inconclusive**, not a pass or a completed
proof of inequivalence. These findings require further investigation; neither
the array-index warnings nor comparison failures are established as harmless.
The black-box report includes technology-library power-model entries and was
not fully audited. Console capture used the default tool-log filename, so the
log may also have been interleaved and needs a clean rerun for further analysis.
The initial and provisional logs are respectively
`$HOME/nn-formality-85izqg/formality.log` and
`$HOME/nn-formality-waived-LlLQHw/formality.log`.

The extended wrapper diagnostic run is
`$HOME/cvw-retry-2343/cvw/synthDC/runs/wallypipelinedcore_nocache_sync1_rv64imc_orig_saed32psynnm_250_MHz_2026-12-20-03-07__extdiag-030752-3405551`,
and its console log is `$HOME/extdiag-030752-3405551.console.log`.

The report directories are
`$HOME/cvw-baseline.SDBO8n/synthDC/runs/wallypipelinedcore_nocache_sync1_rv64imc_orig_saed32psynnm_250_MHz_2026-12-19-00-48__nobpredbase/reports`
and
`$HOME/cvw-retry-2343/cvw/synthDC/runs/wallypipelinedcore_nocache_sync1_rv64imc_orig_saed32psynnm_250_MHz_2026-12-19-01-27__nobpredext/reports`.
The shared configuration is `$HOME/cvw-nobpred-config.IbtmdI`; the logs are
`$HOME/cvw-nobpred-baseline-log.fCIh5P` and
`$HOME/cvw-nobpred-extended-log.zZx3t3`. Both logs reached the end of the
script; the Git lookup failure reflects the source copies' missing `.git`
directories. The `tee` pipeline can mask the Design Compiler exit status, so
log and report checks remain necessary.

## Full-shape projection cycle run on Wally/Verilator (Dec 18)

Ran the X1 kernel on the existing cache-enabled `rv64gc` Verilator testbench as
a full-shape functional and timing check. The program passed all output checks
for the synthetic `197 x 192 x 192` projection and printed checksum
`-10185794`. The measured matrix kernel took `7,914,604` cycles. Verilator
reported `985.166` seconds wall time and `982.641` seconds CPU time on one
thread for the whole simulation.

This was not the friend-style no-cache configuration: it used Wally's existing
`rv64gc` testbench and is not an apples-to-apples result for the friend's
memory setup. Only the matrix kernel is included in the cycle count; setup,
scalar reference calculation, and output validation are outside that measured
region. The run is one synthetic projection operator, not full DeiT-Tiny
inference.

## No-cache RV64IMC projection cycle run (Dec 18)

Added and generated the Wally derivative `nocache_sync1_rv64imc` for the
project's RV64IMC workload. It retains M/C, disables A/F/D and both caches,
sets `IDIV_ON_FPU=0`, and uses the base synchronous RAM with `RAM_LATENCY=0`
and bursts disabled. The X1 full-shape projection passed every output check
with checksum `-10185794`; its measured matrix kernel took `26,557,765`
cycles. Verilator 5.036 reported `1,188.215` seconds simulation wall time
(`1,185.450` seconds CPU on one thread); the first configuration build took
another `107.259` seconds. The matching B1 baseline also passed with the same
checksum and took `241,021,427` kernel cycles. Its simulation took `2,678.674`
seconds wall time (`2,675.501` seconds CPU on one thread). Thus X1 used about
9.08x fewer kernel cycles (88.98% fewer). Whole-simulation wall time improved
by about 2.25x; it includes setup, reference calculation, and output checking,
so it is not the same metric as the kernel-cycle ratio.

This no-cache result is the friend-style memory setup, not an area/timing
measurement or full-model inference result. The cycle count covers only the
matrix kernel; the simulation wall time also includes setup, scalar reference
calculation, and output validation. It is still one synthetic projection
operator, not full DeiT-Tiny inference.

### Approximate CPI for the no-cache projection

Profiled the saved Wally B1 and X1 projection ELF files with Spike's PC
histogram, using `rv64imc_zicsr_zicntr` so the binaries' `rdcycle` reads are
legal; X1 also used the Xqmac extension. Both Spike runs completed. The saved
ELFs were converted with `riscv64-unknown-elf-objcopy` and checked against
their saved Wally `.memfile` images. Their hashes, counts, and limitations are
recorded in `results/wally_projection_cpi_estimate.json`; the original Wally
run did not record ELF hashes.

| Variant | Wally kernel cycles | Spike function instructions | Estimated CPI |
|---|---:|---:|---:|
| B1 | 241,021,427 | 51,101,613 | 4.7165 |
| X1 | 26,557,765 | 5,712,813 | 4.6488 |

This divides Wally cycles by Spike's instruction count from the corresponding
saved ELF. It is not a direct Wally retired-instruction measurement: the
cycle region also includes small counter/call boundary overhead while the
Spike histogram counts only the function. Identical instruction retirement
across the two simulators is assumed rather than independently measured.

### Direct Wally CPI for the no-cache projection (Dec 19)

Ran `bash scripts/run_wally_projection.sh projection-cpi` on separately
instrumented B1 and X1 ELFs using the same no-cache derivative and Verilator
5.036. These read `rdcycle`, then `rdinstret`, call the projection kernel,
then read `rdinstret` and `rdcycle`. Both variants passed every output check
with checksum -10185794:

| Variant | Wally cycles | Wally retired instructions | Direct CPI |
|---|---:|---:|---:|
| B1 | 241,021,478 | 51,101,615 | 4.7165 |
| X1 | 26,557,718 | 5,712,815 | 4.6488 |

Both counts include the function call and small counter-boundary overhead;
the cycle and instruction read intervals are slightly offset. The
instrumentation changes the binary and the cycle counts differ slightly
from the original cycle-only runs above. Independently running these same
ELFs in Spike gave the same retired-instruction counts. The Wally runs took
approximately 38.9 minutes for B1 and 26.1 minutes for X1. Their UART log
and ELF hashes, configuration hash, and limitations are saved in
`results/wally_projection_direct_cpi.json`. This direct Wally measurement
supersedes the earlier cross-simulator estimate for reporting CPI.

## Three-head attention Q.K^T operator (Dec 18)

Added a second synthetic DeiT-Tiny-shaped operator: the pre-softmax attention
score matrix for three heads, with each head computing `197 x 64` by `64 x 197`.
The 64-element reduction is divisible by eight, so X1 uses Xqmac8 for every
eight-lane group. Inputs are deterministic generated INT8 values; this test
does not include Q/K projection, score scaling, softmax, or real checkpoint
activations.

B0, B1, and X1 all passed every output comparison in Spike and produced the
same checksum `6785080`. The function-local instruction profiles are:

| Build | Dynamic kernel instructions | Xqmac8 instructions |
|---|---:|---:|
| B0 (`-O0`) | 354,178,672 | 0 |
| B1 (`-O2`) | 52,980,256 | 0 |
| X1 (`-O2` + Xqmac8) | 6,408,269 | 931,416 |

X1 used about 8.27x fewer kernel instructions than B1. The Xqmac8 count equals
7,451,328 MACs divided by eight. These are Spike instruction counts, not
cycle measurements. The B1/X1 no-cache Wally cycle ELF files are prepared by
`make -C src/test_mac wally-attention-qk-bench`; run them through the
`nocache_sync1_rv64imc` Verilator testbench with:

```sh
bash scripts/run_wally_projection.sh attention-qk
```

The no-cache Wally/Verilator run completed with these results:

| Build | Kernel cycles | Whole simulation wall time |
|---|---:|---:|
| B1 (`-O2`) | 250,111,141 | 2,408.397 s |
| X1 (`-O2` + Xqmac8) | 24,703,712 | 1,551.090 s |

Both runs compared every output against the scalar reference and passed with
checksum `6785080`. X1 used about 10.12x fewer kernel cycles (90.12% fewer);
whole-simulation wall time improved about 1.55x. Each simulation used one
thread. Input generation, K layout transposition, reference calculation, and
output checking are outside the timed kernel. In a real Transformer, K is an
activation, so arranging or transposing it may have a runtime cost not
included in this measurement. This is not complete attention or full inference.

## Synthetic quantized projection with Xrequant8 (Dec 18)

Added an INT8-output `197 x 192 by 192 x 192` projection, using generated
activations, weights, biases and per-channel requantization parameters. The
kernel applies a nonzero input zero-point correction and bias before scaling,
rounding and saturating to INT8. Bias correction and parameter packing are
prepared outside the timed/profiled kernel. The fixed-point parameters are
synthetic: this is not the checkpoint-backed fixture or an accuracy result.

Both variants use Xqmac8 for the dot products. X1 uses the C requantization
reference; X2 replaces it with Xrequant8. Spike compared every output against
a scalar reference and both passed with checksum `119227`: 6,127 low-saturated,
6,853 high-saturated, and 24,844 interior outputs. An independent NumPy
calculation reproduced these totals.

| Variant | Dynamic kernel instructions | Instructions/output | Xrequant8 |
|---|---:|---:|---:|
| X1: scalar requantization | 6,343,420 | 167.71 | 0 |
| X2: Xrequant8 | 5,902,720 | 156.06 | 37,824 |

For these 37,824 outputs, X2 uses 6.95% fewer function-local Spike
instructions than X1 (1.075x fewer). Both execute 907,776 Xqmac8 instructions.
These are Spike instructions, not Wally cycles or an end-to-end speedup.

The matching no-cache Wally/Verilator run gave:

| Variant | Kernel cycles | Cycles/output | Whole simulation wall time |
|---|---:|---:|---:|
| X1: scalar requantization | 29,703,087 | 785.30 | 1,433.876 s |
| X2: Xrequant8 | 21,873,356 | 578.29 | 1,008.377 s |

Both matched every scalar-reference output and checksum `119227`. X2 used
26.36% fewer kernel cycles (1.36x speedup); simulation wall time improved
about 1.42x. The measurement excludes input generation, precomputed bias and
zero-point correction, parameter packing, and output verification. It is not
a full-model speedup or a checkpoint-backed accuracy result.

```sh
make -C src/test_mac quantized-projection-test profile-quantized-projection
# Requires the same configured WALLY/RISCV and Verilator as above.
bash scripts/run_wally_projection.sh quantized
```

## Checkpoint-backed query projection on Spike (Dec 18)

Prepared a bare-metal `197 x 192 by 192 x 192` query projection from the
exported `facebook/deit-tiny-patch16-224` checkpoint at revision
`b3428f18dcc7b543470d07f14b4a4157815d1880`. The checkpoint weights and
captured activations use the existing W8A8 fixture; its inputs and input
calibration come from synthetic images. Output scale and zero point are
calibrated from the same fixture's float query output, not a held-out dataset.
Bias and activation zero-point correction are precomputed outside the kernel.
These results therefore are not evidence of model accuracy or full inference.

The preparation script recomputes and checks the exported INT32 accumulators,
derives per-channel fixed-point multipliers for the INT8 output scale, and
generates an independent NumPy expected INT8 tensor. All 37,824 outputs for
B1 (scalar MAC and scalar requantization), X1 (Xqmac8 and scalar
requantization), and X2 (Xqmac8 and Xrequant8) matched that tensor in Spike,
with checksum `-225728`. The dequantized fixed-point output differed from the
float query output by mean absolute error `0.0136372` and maximum absolute
error `0.0756051` on this same synthetic fixture only.

| Variant | Function-local Spike instructions | Xqmac8 | Xrequant8 |
|---|---:|---:|---:|
| B1 | 51,727,186 | 0 | 0 |
| X1 | 6,338,386 | 907,776 | 0 |
| X2 | 5,902,720 | 907,776 | 37,824 |

X2 uses about 8.76x fewer instructions than B1 and 6.87% fewer than X1.
These counts exclude fixture setup and are not cycle counts.

The no-cache Wally B1, X1, and X2 runs passed every output check with checksum
`-225728`. Their kernel cycles were `243,489,563`, `29,611,631`, and
`21,873,357`, respectively. X1 uses 8.22x fewer cycles than B1; X2 uses
11.13x fewer than B1 and 26.13% fewer than X1 (1.35x speedup). Whole
simulation wall times were 1,105.536 s, 155.145 s, and 118.018 s,
respectively. Fixture preparation, parameter packing, and output verification
are outside the timed kernel.

```sh
# First create build/deit_tiny_layer0_query_w8a8.npz as described in README.
make -C src/test_mac checkpoint-query-test profile-checkpoint-query
# Requires the configured WALLY/RISCV and Verilator.
bash scripts/run_wally_projection.sh checkpoint-query
```

Generated headers, metadata, binaries and profile JSON stay under ignored
`build/`. Check the checkpoint license before sharing any derived artifacts.

## Checkpoint-backed key and value projections

The exporter now also selects the layer-0 key and value projections from the
same checkpoint revision. The three fixtures were checked to have identical
quantized input arrays, input scale, and zero point, using the same four
synthetic calibration images. Output quantization for each projection is
calibrated against that projection's float output on the evaluation sample.

For each operator, separate bare-metal B1/X1/X2 Spike programs matched all
37,824 fixed-point reference outputs:

| Projection | Output checksum | Mean absolute error | Max absolute error |
|---|---:|---:|---:|
| Query | -225728 | 0.0136372 | 0.0756051 |
| Key | 566882 | 0.0138559 | 0.0809305 |
| Value | -353444 | 0.0182519 | 0.1056267 |

Errors compare the dequantized fixed-point INT8 outputs with the float
projection outputs on the same synthetic-input calibration sample. They are
not model accuracy measurements. These initial projection tests ran as
separate programs. A subsequent connected stage is described below.
No key/value Wally cycle or complete-block result has been measured.

## Connected checkpoint Q/K/V and attention scores

The bare-metal stage runs all three projections from the same fixture input,
then computes three 197 x 197 Q.K^T matrices from the actual quantized Q and
K outputs. This original score-stage profile computes and checks V but does
not include its subsequent use.
The score computation applies both output zero-point corrections and packs
the K heads at runtime. The generated NumPy reference independently computes
the centered INT32 scores. All B1/X1/X2 Spike programs match all 113,472
projection values and 116,427 scores; score checksum is `110086173`.

| Variant | Dynamic instructions in `run_attention` | Xqmac8 | Xrequant8 |
|---|---:|---:|---:|
| B1 | 209,241,432 | 0 | 0 |
| X1 | 26,503,646 | 3,654,744 | 0 |
| X2 | 25,318,462 | 3,654,744 | 113,472 |

The function includes the three projections, parameter packing, K packing,
zero-point correction, and score calculation, but not fixture generation
or output validation. It performs 29,237,952 MACs. X2 executes 8.26x fewer
function-local instructions than B1 and 4.47% fewer than X1. These are Spike
instruction counts, not Wally cycles or a full-model speedup.

Scores are unscaled INT32 values: dequantization uses the product of the Q and
K output scales. The score-stage profile excludes division by sqrt(64),
softmax, and score-times-V, which are measured separately below. The output
projection is also measured separately below; residuals, normalization, and
MLP remain missing. The
fixture uses synthetic images and same-sample output calibration. No
connected-stage Wally cycle measurement or complete block is claimed.
Reproduction commands are in the README.

The projection kernel was extracted for reuse in the connected stage.
Afterward, the standalone query's B1 and X1 Spike function counts were
51,727,185 and 6,338,385, one instruction below the earlier recorded counts;
X2 remained 5,902,720. The earlier Wally numbers above are measurements of
the earlier builds, not new Wally measurements of the extracted kernel.

## Connected integer softmax and weighted V

The same program now consumes the computed scores and V. It subtracts each
row's maximum, applies the Q/K scale and 1/sqrt(64) using an offline-generated
fixed-point exponential table, and encodes relative weights as INT8 with
zero point -128 and a per-row normalization factor. Fractional remainders are
carried across each row. It packs V at runtime, computes weighted sums using
scalar MACs or Xqmac8, and requantizes the context to the V output scale.
Three padded zero-contribution tokens permit eight-lane MACs.

All B1/X1/X2 Spike programs match 116,427 integer softmax weights and 37,824
context values, in addition to the Q/K/V and score checks. Context checksum:
`-339917`. Directed integer tests cover uniform and extreme rows, fractional
weight carry, padding, and normalization.

| Variant | Dynamic instructions in `run_softmax_value` | Xqmac8 | Xrequant8 |
|---|---:|---:|---:|
| B1 | 57,433,380 | 0 | 0 |
| X1 | 10,190,031 | 945,600 | 0 |
| X2 | 9,850,772 | 945,600 | 37,824 |

This function includes softmax, normalization, V packing, weighted sums,
and context requantization, but excludes the earlier Q/K/V and Q.K^T stage
and output verification. X2 executes 5.83x fewer function-local Spike
instructions than B1 and 3.33% fewer than X1. These are not cycle counts.
The 945,600 Xqmac8 instructions include three padded tokens per dot product;
the useful score-times-V computation is 7,451,328 MACs.

Against floating-point softmax and weighted V computed from the **same
quantized Q/K/V**, the fixture's normalized weights have mean absolute
error `0.0003464` and maximum `0.0024759`; dequantized context mean
absolute error is `0.0149565` and maximum `0.0641273`. These are approximation
errors on one synthetic-input calibration fixture, not checkpoint-level
classification accuracy. They do not include Q/K/V quantization error
against the original float model. This profile excludes the output projection.

## Checkpoint attention output projection

The connected program now converts the INT8 weighted-V context from the V
output scale and zero point to the output projection's independently
calibrated input scale and zero point. It then applies the checkpoint's
`attention.output.dense` INT8 weights, bias, and output requantization.
All B1/X1/X2 Spike programs match all 37,824 converted inputs and all 37,824
projection outputs against the integer reference. Output checksum: `-321827`.
One converted input equals -128 and none equals 127; these are boundary counts,
not counts of values necessarily clipped.

| Variant | Dynamic instructions in `run_output_projection` | Xqmac8 | Xrequant8 |
|---|---:|---:|---:|
| B1 | 52,363,270 | 0 | 0 |
| X1 | 6,974,471 | 907,776 | 0 |
| X2 | 6,169,233 | 907,776 | 75,648 |

The measured function includes context conversion, parameter packing, and
projection, but excludes earlier attention stages and verification. X2 uses
8.49x fewer function-local Spike instructions than B1 and 11.55% fewer than
X1. Its Xrequant8 count includes one conversion and one output
requantization per element. No connected-stage Wally cycles are claimed.

Against the original float checkpoint attention output on the same synthetic
image, the final dequantized output has mean absolute error `0.0152042` and
maximum `0.1091029`. This includes the connected integer attention
approximations, but it uses the same sample for output calibration and is not
held-out model accuracy. The block's residual connections, normalization,
MLP were not part of that standalone attention benchmark. The subsequent
complete-block experiment below supersedes the earlier coverage limitation.

## Checkpoint-backed complete Transformer block

The earlier projection and attention figures record their original builds.
After generalizing the projection helper for the MLP, re-profiling the query
kernel yielded 51,727,580 B1, 6,338,780 X1, and 5,903,113 X2 instructions,
approximately 400 more per run than the earlier query builds. The historical
Wally measurements have not been repeated for this generalized helper.

The matching DeiT-Tiny layer-0 captures and projection fixtures were checked
for the same checkpoint revision, preprocessing, synthetic image hashes, and
calibration inputs. The bare-metal block starts with the captured block input,
computes integer LayerNorm, Q/K/V attention, the output projection, first
residual, second LayerNorm, 192-to-768 MLP, GELU, 768-to-192 MLP, and second
residual. LayerNorm uses integer mean, variance, integer square root, and
fixed-point gamma/beta with a nonzero epsilon term. GELU uses an offline INT8
lookup table. All tensors are statically allocated.

| Variant | Spike `minstret` around block | Relative to B1 |
|---|---:|---:|
| B1 scalar | 736,236,086 | 1.00x |
| X1 Xqmac8 | 97,755,766 | 7.53x fewer |
| X2 Xqmac8 + Xrequant8 | 93,297,869 | 7.89x fewer |

The region includes runtime packing, both normalization and residual stages,
all attention and MLP work, and call/counter overhead. It excludes the output
validation and printing. X2 uses 4.56% fewer instructions than X1. These are
Spike retired-instruction counts, not Wally cycles or full-model speedups.
All three configurations matched every intermediate NumPy integer reference and
all 37,824 final output bytes, checksum -3062695. The attention scores checksum
is 111164974; it differs from the standalone attention experiment because this
block computes its own quantized first LayerNorm.

On the first of the same four synthetic calibration images, the dequantized
block output has mean absolute error 0.0399751 and maximum 0.2208380 versus
the float checkpoint block. Block activation scales use all four images;
attention projection output scales use the first image. This is a same-data
numerical bring-up comparison, not held-out classification accuracy. No
complete-block Wally cycles, area, critical path, or Fmax have been measured.

Reproduce after exporting the four matching projection fixtures:

```sh
.venv/bin/python scripts/export_deit_tiny_block.py \
  --revision b3428f18dcc7b543470d07f14b4a4157815d1880
make -C src/test_mac checkpoint-block-test
```

Generated reference arrays and the JSON summary are in the ignored
`build/checkpoint-block/` directory. Do not redistribute checkpoint-derived
files without reviewing the checkpoint license.

### Layer-1 bring-up toward full-model execution

The same checkpoint's layer 1 was exported using one synthetic image for
both calibration and evaluation. An independently generated integer reference
and B1, X1, and X2 Spike runs matched every checked intermediate and all
37,824 output bytes, with checksum -2876641. The measured block regions
retired 735,969,642, 97,527,737, and 93,066,402 instructions respectively.
The dequantized block output had mean absolute error 0.028114 and maximum
0.150698 against the float layer on that same image.

This is a separate block with a captured float-model input, not a chain of
layer 0 into layer 1 or a full-model result. The image is not held out and
the counts are Spike instructions, not Wally cycles. Commands and fixture
paths are in the multi-layer bring-up section of `docs/README.md`.

An additional two-block fixture test used the same single synthetic image for
both layers. The generated integer output of layer 0 was requantized offline
and used as the input to layer 1. Separately run B1, X1, and X2 Spike binaries
matched their integer references for both blocks; output checksums were
-3100371 and -2876373. The second block's output had mean absolute error
0.042052 and maximum 0.251433 against the float checkpoint layer. This is not
a single runtime chain: input transfer and requantization occurred offline,
outside the measured block regions. It is not full inference or held-out
accuracy.

### Complete model fixture in Spike

A later experiment compiled a single RV64 program containing the quantized
patch projection and positional/class token addition, all 12 checkpoint-backed
Transformer blocks, the final LayerNorm, and the 1,000-class classifier.
One deterministic synthetic RGB image (seed 20261017) was used both for
calibration and evaluation. The host performed image preprocessing and
quantized the patch inputs before the run. The program performs inter-layer
requantization at runtime and checks all layer outputs and logits against the
generated integer reference. Patch projection computes one extra dummy row
for the class token and replaces that row before the positional addition.

| Variant | Spike retired instructions | Result |
|---|---:|---|
| B1 scalar | 9,051,399,371 | passed |
| X1 Xqmac8 | 1,207,189,925 | passed |
| X2 Xqmac8 + Xrequant8 | 1,149,291,148 | passed |

These are sums of the measured patch-embedding, encoder-layer, and classifier
regions, including inter-layer requantization, buffer copies, calls, and
counter overhead. B1 also passed when run without loading the Spike custom
extension. They exclude host preprocessing and fixture generation,
checks, argmax, and printing. X2 retired 7.88x fewer instructions than B1.
All three produced logit checksum -14620 and top class 549; the float
checkpoint also selected class 549. Mean absolute logit error was 0.096870
and maximum error 0.439895 on that same image. Saving those same synthetic
pixels as a PNG and supplying `--image` produced the same X2 result; this
checks the file-input path, not a second independent sample.

This is one image-specific test fixture, not a dynamic-image binary or
held-out classification accuracy. Spike instructions are not Wally cycles.
The X2 executable has 6,656,828 bytes of text, 72 bytes of data, and
17,142,496 bytes of BSS, including test-specific per-layer buffers. A
full-model Wally run and validated hardware cost have not been established.
The reproduction commands are in `docs/README.md`; the checkpoint-derived
fixtures stay in ignored `build/`.

### Separate calibration and evaluation

The full-model flow also supports a separate evaluation image. With synthetic
calibration seeds 20261017 and 20261018 and evaluation seed 20261099,
projection output scales and other activation scales were derived from the
calibration captures only. Replacing the evaluation image in a separate
layer-0 query export left its calibration values and output scale unchanged.
Duplicate decoded image pixels are rejected, and fixtures record the distinct
evaluation source so layers cannot silently mix inputs.

B1, X1, and X2 matched their integer references in Spike, retiring
9,052,029,197, 1,207,781,323, and 1,149,788,320 instructions respectively.
All produced logit checksum -9012 and class 549, matching the float
checkpoint's top class. Mean absolute logit error was 0.100385 and maximum
0.427946. This is one unlabeled synthetic evaluation image, not a held-out
dataset accuracy measurement; host preprocessing and validation remain
outside the measured regions. Commands are in `docs/README.md`.

## Data-cache size exploration (Dec 19)

Compared the existing Wally D-cache at 1 KiB and 4 KiB using two separately
compiled 16-token synthetic Xqmac8 kernels. Each pair uses the same ELF,
single-cycle synchronous memory and configuration, except for D-cache
capacity. Both caches are direct-mapped with 64-byte lines; the instruction
cache is disabled. A configuration comparison confirmed that capacity is
the only parameter difference within the pair.

| Workload | 1 KiB cycles | 4 KiB cycles | Retired instructions | 4 KiB reduction |
|---|---:|---:|---:|---:|
| 16 x 192 by 192 x 192 projection | 2,144,887 | 2,057,681 | 463,996 | 4.07% |
| 3 x (16 x 64 by 64 x 197) attention Q.K^T | 1,934,124 | 1,834,970 | 520,519 | 5.13% |

Every output matched the scalar reference for both sizes. Checksums were
5882878 for projection and -3009554 for attention. Spike retired the same
number of instructions as Wally for each instrumented binary. The
projection's 1 KiB configuration was run twice and reported identical counts.
The timing regions include small counter and call overhead, but exclude
input generation, reference calculation and output checking; the attention
region also excludes K transposition. Preparation and reference calculation
influence the cache state at entry. These results do not measure cache misses,
stall causes, cache area, full attention, or full-model inference.

An initial 64 KiB direct-mapped configuration did not compile: Verilator
reported out-of-range cache index selections. No 64 KiB result is claimed;
the reported 4 KiB configuration compiled without suppressing that warning.

With `WALLY` and `RISCV` set as in `docs/README.md`, reproduce with:

```sh
python3 scripts/run_wally_cache_study.py projection
python3 scripts/run_wally_cache_study.py attention-qk
```

The runner creates named derivative configs without overwriting different
existing files and records logs and result JSON under `build/wally-cache-study/`.
The recorded result summaries and hashes are
`results/wally_cache_projection.json` and `results/wally_cache_attention.json`.

## Complete-block stage profile (Dec 19)

Built separate B1 and X2 block binaries with retired-instruction reads at
stage boundaries and ran them in Spike. Both again passed all stage checks
and 37,824 final output checks with checksum -3062695. The 10 intervals cover
both normalizations, Q/K/V plus scores, softmax plus weighted V, the
attention output projection, both residuals, the MLP projections and GELU.
The measurements include small boundary overhead and are not cycle counts.

| Stage | B1 instructions | X2 instructions | X2 share |
|---|---:|---:|---:|
| Q/K/V and scores | 209,241,490 | 25,318,472 | 27.14% |
| Softmax and weighted V | 57,433,695 | 9,851,087 | 10.56% |
| Attention output | 52,362,945 | 6,169,071 | 6.61% |
| Both MLP projections | 411,094,691 | 45,855,974 | 49.15% |
| Other stages and outer overhead | 6,103,299 | 6,103,299 | 6.54% |
| Total | 736,236,120 | 93,297,903 | 100% |

The total includes 12 instructions outside the stage intervals. The
instrumented totals are 34 instructions higher than the original B1 and X2
block totals. This identifies instruction contributions, not memory stalls
or the block's Wally cycle bottleneck.

Run `make -C src/test_mac profile-checkpoint-block-stages` after preparing the
block fixtures as described in `docs/README.md`. The recorded output, stage
counts, ELF hashes and limitations are in
`results/checkpoint_block_stage_profile.json`. A subsequent uninstrumented
B1/X1/X2 regression reproduced all original counts and checksums.
# Full-model shared scratch workspace

The 12 encoder layers execute sequentially and now reuse one static scratch
workspace rather than reserving a copy for every layer. This optimization is
non-reentrant; simultaneous model calls require independent workspaces, which
the current fixture does not provide.

On the held-out fixture in `results/full_model_heldout_spike.json`, the old
and new X2 ELF files were measured with `riscv64-unknown-elf-size`. BSS fell
from 17,142,496 to 1,533,672 bytes (91.05%); text + data + BSS fell from
23,799,496 to 8,190,672 bytes (65.58%). Text in this Berkeley-format output
includes read-only fixture contents, including weights, image and expected
outputs. These totals exclude stack, linker padding, debug sections and host
preprocessing. They are neither peak memory nor hardware area.

The rebuilt B1, X1 and X2 models passed all checks with checksum -9012 and top
class 549, retiring 9,052,025,669, 1,207,781,323 and 1,149,788,320 Spike
instructions, respectively. X2's count is unchanged; B1 differs slightly
from the previous build. Rebuild commands are in `docs/README.md`, and the
measurements are recorded in `results/full_model_shared_workspace_spike.json`.
Calibration uses two synthetic images and evaluation uses one distinct
unlabeled synthetic image; the result does not measure classification accuracy
or full-model Wally cycles.

# Multiple held-out full-model inputs

The X2 fixture was also run on synthetic seeds 20261100 and 20261101, using
the same two calibration images as seed 20261099. All three pass all 12
integer layer checks and the classifier check in Spike. Their integer/float
top-1 classes are 549/549, 930/549, and 549/549, respectively. Their
respective mean absolute logit errors are 0.100385, 0.103511 and 0.095423;
maximum errors are 0.427946, 0.479826 and 0.424791.

The two newer X2 runs retired 1,149,797,425 and 1,149,792,248 instructions.
Selected calibration activation arrays and projection calibration parameters
were checked for equality across all 12 layers and all three runs. The first
run was measured separately; the other two were generated using
`scripts/run_full_model_evaluation.py`. Machine-readable results and hashes
are in `results/full_model_heldout_batch_spike.json`.

The integer and float models agree for two of three unlabeled synthetic
images. This is not a classification-accuracy measurement. Each binary embeds
one image, host preprocessing and validation are excluded, and these are Spike
instructions, not full-model Wally cycles.

# Classifier mismatch diagnostic

The three held-out model heads were regenerated from their existing integer
encoder outputs with the original calibration inputs. The regenerated headers,
top classes and checksums match the tested fixtures. The enhanced head summary
also reports pre-clamp fixed-point logits and runs a host-side hybrid check:
the dequantized integer encoder output is passed through the checkpoint's
floating-point final LayerNorm and classifier.

For seed 20261100, the original float checkpoint selects class 549, while the
integer model selects 930. The hybrid float head applied to the integer encoder
output also selects 930; the pre-clamp classifier values likewise select 930.
The final INT8 logits have a two-way maximum tie and one value is clipped
above the INT8 range. Output clipping alone does not explain the prediction
change. The observed discrepancy is already present at or before the encoder
output, but this experiment does not identify a specific earlier operation.

The other two held-out seeds select class 549 in all these paths. Full results
are in `results/full_model_logit_diagnostics.json`. These host-only diagnostic
calculations use unlabeled synthetic inputs and do not measure accuracy or
modify bare-metal execution and instruction counts.

# Encoder boundary drift diagnostic

The three existing held-out fixtures were analyzed with
`scripts/analyze_encoder_drift.py`. At each of the embedding and twelve
encoder boundaries, the generated integer output was dequantized and the
remaining checkpoint layers and classifier were run on the host in float.
The original float activation at each boundary was also replayed through the
same suffix and checked against the original float logits.

For seed 20261100, the hybrid float suffix chooses class 549 using the
integer embedding output but 930 using the integer layer-0 output. Their
mean absolute logit errors against the original float checkpoint are 0.012746
and 0.050711 respectively. Replacing layer 0 with its float implementation
on the same integer input, then quantizing its output with the calibrated
layer-0 output parameters before the suffix, selects class 38 and has
mean absolute logit error 0.023580. Thus both the boundary and the block
computation affect this example; no individual operator has been isolated.
The other two inputs retain class 549 at every original integer boundary.

Full outputs are in `results/encoder_drift_20261099.json`,
`results/encoder_drift_20261100.json`, and
`results/encoder_drift_20261101.json`. These are host-side interventions on
three unlabeled synthetic images, not bare-metal execution, a performance
measurement, or classification accuracy.

# Calibration-size comparison on one held-out image

The same evaluation image (synthetic seed 20261100) was rerun with four
calibration images (seeds 20261017--20261020), rather than the previous
two (20261017--20261018). The evaluation hash and pinned checkpoint match,
and the first two calibration hashes are identical. Each X2 full-model
binary passed its generated integer-reference checks in Spike.

| Synthetic calibration images | INT8 top-1 | Float top-1 | Mean absolute logit error |
|---:|---:|---:|---:|
| 2 | 930 | 549 | 0.103511 |
| 4 | 549 | 549 | 0.097581 |

The four-image run retired 1,149,558,775 instructions; the prior two-image
run retired 1,149,797,425. These are counts for different quantized fixtures,
not full-model Wally cycles. The evaluation image is unlabeled and synthetic:
agreement on this one case is not classification accuracy or proof that
four-image calibration is generally better. Data and hashes are in
`results/full_model_calibration_comparison.json`.

To reproduce the four-image fixture with the installed checkpoint and toolchain:

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
.venv/bin/python scripts/run_encoder_bringup.py \
  --output-dir build/calibration4-captures --synthetic-images 4 \
  --seed 20261017 --evaluation-seed 20261100
.venv/bin/python scripts/run_full_model_bringup.py \
  --captures-dir build/calibration4-captures --output-dir build/calibration4-model \
  --synthetic-images 4 --seed 20261017 --evaluation-seed 20261100
```

The labeled-manifest runner was also smoke-tested end to end using the same
synthetic evaluation pixels saved as PNG and an arbitrary dummy label of 0.
Its X2 model reproduced the two-image result (top-1 930, checksum -10455,
1,149,797,425 retired instructions), and the summary recorded the supplied
label and separate correct counts. The dummy label and resulting counts are
not ground truth and must not be reported as classification accuracy.
