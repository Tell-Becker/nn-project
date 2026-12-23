AI Usage:

Tools
GitHub Copilot in VS Code
ChatGPT, for understanding code and implementation details
Claude, for reviewing design documents against course requirements

What AI helped with:
Setting up the initial build and test configuration for B0/B1 (Makefile, flags, disassembly targets)
Developing and checking C tests and the matmul kernel code
Debugging and verifying test results
Establishing the Xqmac8 C reference, instruction encoding, Spike extension, and Spike test
Developing the small scalar and Xqmac8 matrix-kernel test and its Make target
Establishing the initial larger synthetic projection benchmark, B0/B1/X1 builds, and Spike instruction profiler

On 2026-10-16, Copilot assisted with the initial implementation of a provisional projection-shaped benchmark, building it as scalar B0/B1 and Xqmac8 X1, collecting function-local Spike instruction counts, and documenting limitations. The shape uses generated data and has not been checked against a selected checkpoint.

Copilot assisted with the initial implementation of the checkpoint-backed DeiT-Tiny W8A8 query projection exporter and its NumPy quantization/reference tests. The author must review the export, check the checkpoint model-card license before redistributing model artifacts, and avoid treating synthetic-input results as an accuracy claim.

On 2026-10-18, Copilot assisted with running the eight NumPy tests and exporting the layer-0 query projection from the selected checkpoint at an immutable revision. The tests passed after correcting the signed zero-point round-trip assertion and the Transformers base-model lookup. The export used synthetic calibration images; its output error is recorded as a bring-up result, not an accuracy claim.

Asked how the bare-metal flow works: Make, the ELF, and Spike.

Set up and modified src/test_mac/Makefile to build B0 (-O0) and B1 (-O2) for RV64IMC + Zicsr with separate disassemblies.

Developed the first INT8 dot-product and small matmul tests in test_mac.c, with reference versions and a boundary case.

Moved the matmul into mac_kernels.c and added a provisional DeiT-Tiny projection benchmark. Host build, RV64 build, and Spike all passed.

Added and tested the host-only Xqmac8 reference with directed and random tests.

Integrated the Xqmac8 encoding, Spike extension, and a test comparing it with the C reference.

Copilot assisted with adding optional Wally cycle reporting to
the synthetic full-shape projection benchmark, creating the B1/X1 runner, and
adding a no-cache single-cycle-memory RV64IMC derivative to the separate
CV-Wally checkout. It ran both variants in Verilator and recorded their
cycle counts and output checks in `docs/EXPERIMENTS.md`. It also drafted an
instructor scope request. The author should review the implementation and report
the synthetic-workload and no-cache limitations; this is not full-model
inference or a physical area/timing result.

Copilot assisted with generalizing the synthetic matrix
benchmark to a three-head attention Q.K^T operator, adding B0/B1/X1 Spike
tests and profiling, and preparing a Wally cycle runner. The values use
generated test data. Copilot also ran the B1/X1 no-cache Wally comparison;
its timed region excludes K transposition. Complete attention/block evaluation
remains outstanding.

Copilot helped integrating Xrequant8 in a synthetic INT8-output
projection, compared X1 and X2 in Spike and Wally, and independently checked
the result summary with NumPy. It is not checkpoint-backed inference or a full
Transformer block.

Copilot helped add bare-metal fixture generator for the exported
checkpoint query operator, validated B1/X1/X2 outputs and instruction counts
in Spike, and completed a Wally cycle comparison. Input and output calibration
use synthetic-input fixture data, not a representative accuracy dataset.

Copilot helped extended the checkpoint exporter to key and value,
checked that query/key/value fixtures use identical quantized inputs, and
verified their separate B1/X1/X2 bare-metal projections in Spike. The
projections are not yet connected into a complete Transformer block.

Copilot helped connected the three checkpoint projection kernels to
an integer, zero-point-corrected pre-softmax attention-score calculation,
and checked and profiled the stage in Spike. At that checkpoint, V was not
yet consumed and softmax and other block operations remained missing.

Copilot helped added fixed-point score scaling, row-scaled INT8
softmax weights, and weighted-V context, checked them in Spike against an
integer reference, and measured approximation error relative to floating-point
softmax on the same quantized inputs. The complete block remains unfinished.

Copilot helped added checkpoint attention-output export and connected
context scale conversion and output projection. It verified and profiled the
three variants in Spike and compared the synthetic-input output with the
checkpoint's float attention output. This is not a held-out accuracy result.

Copilot helped add extended the checkpoint fixture flow to all 12 encoder
layers, added integer patch embedding and classification, and tested the
complete B1/X1/X2 fixture in Spike. The single evaluation image was synthetic
and also used for calibration; preprocessing occurred on the host. The author
must review the implementation and avoid presenting this as held-out accuracy
or a full-model Wally cycle result.

Copilot helped add separate calibration and evaluation image support
and tested a synthetic held-out full-model fixture in Spike. One unlabeled
synthetic image does not establish classification accuracy.

Copilot helped  shared the sequential encoder layers' scratch workspace,
reran B1/X1/X2 in Spike, measured linked section sizes, and updated the local
report and presentation. The shared workspace is non-reentrant; the BSS
measurement excludes stack and is not hardware area.

Copilot helped add a multiple-input held-out evaluation runner,
checked calibration consistency across three synthetic inputs, reran X2 for
two new inputs, and updated the local report and presentation. Integer and
float top-1 predictions differed for one image; the inputs have no ground
truth and do not establish classification accuracy.

Copilot helped ad host-side pre-clamp and hybrid-head diagnostics,
tested them on the three synthetic held-out fixtures, and updated the report
and presentation. The diagnostics localize the observed discrepancy only to
at or before the encoder output; they do not prove an individual cause.

Copilot helped add and ran layer-boundary and single-layer float
replacement diagnostics on all three synthetic held-out fixtures. The report
and presentation were updated; the hybrid interventions do not establish an
individual root cause, accuracy, or a hardware performance improvement.

Copilot helped build labeled-image manifest support and tests for the full-model
evaluation runner, including a Spike smoke test with a dummy label. The author
must supply correctly mapped ImageNet-1K labels and distinct calibration images;
no labeled-dataset accuracy has been measured.

Copilot also helped compare two- and four-image synthetic calibration on one
held-out synthetic input and updated the report and presentation. This one
unlabeled example is not evidence of a general accuracy improvement.

Helped generate graphs for final report and go through report structure. 