# Results and conclusions

These are the measured results to use when preparing the report and talk.
They do not establish held-out model accuracy or a validated physical hardware
cost.

## What happened on the complete model?

One checkpoint-backed INT8 DeiT-Tiny fixture ran from patch embedding through
all 12 Transformer layers and the classifier in Spike. B1, X1, and X2 matched
the integer reference and retired **9,051,399,371**, **1,207,189,925**, and
**1,149,291,148** instructions respectively. X2 retired **7.88x fewer**
instructions than B1. All selected class 549, as did the float checkpoint.

The same synthetic image was used for calibration and evaluation; this is not
held-out accuracy. Host-side image preprocessing and quantization, validation,
and argmax are outside the measured regions. These are instructions, not
Wally cycles or an end-to-end cycle speedup.

A separate check calibrated on two synthetic images and evaluated a different
synthetic image. B1, X1, and X2 again matched the integer reference, retiring
9,052,029,197, 1,207,781,323, and 1,149,788,320 instructions respectively.
The float and integer models both selected class 549; mean absolute logit
error was 0.100385. One unlabeled synthetic image cannot establish accuracy.

Two additional held-out synthetic images passed the X2 integer-reference
checks. Across all three held-out images, integer and float top-1 predictions
agree for **2 of 3**; for seed 20261100 the integer result is class 930 and
the float result is class 549. This disagreement matters, but agreement on
three unlabeled synthetic images is not classification accuracy. The three
fixtures use the same calibration images and selected calibration captures
were checked across all layers.

For the differing image, a host-side float final LayerNorm and classifier
applied to the dequantized integer encoder output also select class 930.
The un-clipped integer classifier also selects 930. Thus the discrepancy
is present at or before the encoder output; these checks do not identify
which earlier operation caused it. These hybrid runs are diagnostics, not
bare-metal performance measurements.

For the differing image, a host float suffix selects class 549 after the
integer embedding boundary but 930 after the integer layer-0 boundary.
A float layer 0 on the same integer input, requantized before the suffix,
selects 38. These interventions show sensitivity around the first block but
do not isolate an individual operation or establish a fix.

For that same held-out synthetic image, expanding calibration from two to
four synthetic images changed the INT8 top-1 from 930 to the float model's
549; mean absolute logit error fell from 0.103511 to 0.097581. Both X2
fixtures passed their integer-reference checks. This single unlabeled case
shows calibration sensitivity, not a general accuracy improvement.

The sequential layers now share a scratch workspace. With the same held-out
fixture, X2 BSS fell from 17,142,496 to 1,533,672 bytes (91.05% fewer);
B1/X1/X2 still passed. X2 retired the same 1,149,788,320 instructions; the
rebuilt B1 retired 9,052,025,669. GNU `size` text includes read-only weights
and test data; the BSS figure excludes stack, and the workspace is not
reentrant. This is a test-binary memory measurement, not hardware area.

The batch runner also accepts labeled ImageNet-1K images and reports separate
integer and float top-1 accuracy on those supplied samples. No labeled dataset
has been evaluated, so there is still no measured classification accuracy.
See [README.md](README.md) for the manifest and calibration requirements.

## What did the instructions improve?

- **Xqmac8:** On a synthetic DeiT-Tiny-shaped projection, Wally measured
  241,021,427 scalar B1 kernel cycles versus 26,557,765 X1 cycles: **9.08x
  fewer**. Both matched the reference. Data preparation and checking were
  outside timing.
- **Why:** A separate Wally counter experiment measured 51,101,615 B1 versus
  5,712,815 X1 retired instructions. CPI was similar: 4.7165 versus 4.6488.
  The large kernel improvement therefore mainly comes from executing fewer
  instructions, not from a large CPI change. The counter-instrumented
  binaries differ slightly from the original cycle-only binaries.
- **Xrequant8:** On a synthetic INT8-output projection, adding Xrequant8
  to Xqmac8 reduced Wally kernel cycles from 29,703,087 to 21,873,356
  (**26.36% fewer**) and Spike kernel instructions by 6.95%. Preparation
  was excluded.

These are kernel results, not full-model speedups. Attention Q.K^T also used
10.12x fewer Wally kernel cycles with Xqmac8, but timing excludes runtime
K transposition.

## What remains expensive in the complete block?

The complete checkpoint-backed Transformer block passed in Spike. X2 retired
93,297,869 instructions versus B1's 736,236,086 (**7.89x fewer**).
A separate stage-instrumented X2 run attributes approximately:

| Block stage | Share of retired instructions |
|---|---:|
| Both MLP projections | 49.15% |
| Q/K/V projections and attention scores | 27.14% |
| Softmax and weighted V | 10.56% |
| Attention output conversion and projection | 6.61% |
| Both normalizations, residuals, GELU, and boundary overhead | 6.54% |

These are **instruction shares**, not a cycle or stall breakdown. The block
uses synthetic input and same-data calibration; it has not been timed in
Wally and its numerical error is not held-out classification accuracy.

## Does cache size matter?

For two synthetic 16-token Xqmac8 workloads, a 4 KiB direct-mapped data
cache used 4.07% fewer projection cycles and 5.13% fewer attention-score
cycles than a 1 KiB cache. Both used 64-byte lines, the same synchronous
memory and the same binary per pair, and all outputs matched. Setup affects
the initial cache state; K transposition is excluded for attention.

This is the cache-design exploration listed in the course guide, using the
existing Wally cache rather than a new cache mechanism. Whether it earns credit
is for the instructor to decide. Cache misses, cache area, realistic memory
costs, and full-model impact were not measured.

## What can be said about hardware cost?

In the predictor-disabled Design Compiler comparison, extended total cell
area was **8.32% higher** and IEU area was **30.60% higher**. These are
exploratory report figures, not validated instruction costs. Both runs
missed the 250 MHz constraint and reported many unresolved warnings. Some
outputs appear undriven in the exported cores; both wrapper diagnostics show
constant drivers for those particular bits outside the core. The extended
wrapper's reported cell area is 8.26% higher than the baseline wrapper's.
An extended-wrapper equivalence attempt timed out after reporting unmatched
registers and two failing comparison points; it is inconclusive, not a pass.
The remaining warnings also require investigation. Predictor-enabled results
changed substantially outside the IEU.

Do not claim 250 MHz operation, a reliable maximum frequency, a validated
area overhead, or a performance-per-area result from these runs.

## Evidence

See [EXPERIMENTS.md](EXPERIMENTS.md) for methods, caveats, provenance and
reproduction, and the
[results directory](../results/) for saved measurement data.
