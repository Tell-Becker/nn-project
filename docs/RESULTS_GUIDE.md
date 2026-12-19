# Results and conclusions

These are the measured results to use when preparing the report and talk.
They do not establish full-model inference, model accuracy, or a validated
physical hardware cost.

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
outputs appear undriven in the exported cores; a baseline wrapper diagnostic
shows constant drivers for those particular bits outside the core. The
extended wrapper and overall equivalence remain unchecked. Predictor-enabled
results also changed substantially outside the IEU.

Do not claim 250 MHz operation, a reliable maximum frequency, a validated
area overhead, or a performance-per-area result from these runs.

## Evidence

See [EXPERIMENTS.md](EXPERIMENTS.md) for methods, caveats, provenance and
reproduction, and the
[results directory](../results/) for saved measurement data.
