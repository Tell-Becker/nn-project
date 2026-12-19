# Quantized neural-network acceleration on RV64IMC

This project implements packed INT8 MAC (`Xqmac8`) and fixed-point
requantization (`Xrequant8`) instructions in Spike and CORE-V-WALLY. It
evaluates synthetic DeiT-Tiny-shaped kernels and a checkpoint-backed
Transformer block.

- [Setup, tests, and reproduction commands](docs/README.md)
- [Instruction design](docs/Design.md) and [experiment details](docs/EXPERIMENTS.md)
- [CV-Wally RTL patch and application instructions](rtl/README.md)
- [Report draft](docs/FINAL_REPORT.pdf) and [presentation draft](docs/FINAL_PRESENTATION.pptx)
- [Results and conclusions guide](docs/RESULTS_GUIDE.md)
- [Saved profiling results](results/)

The synthetic projection uses 9.08x fewer Wally kernel cycles with Xqmac8
than the optimized scalar baseline. The complete block has Spike results, not
Wally cycle results. A separate Wally run directly measures projection CPI.
An additional cache-size study compares 1 KiB and 4 KiB D-caches on two
synthetic 16-token kernels.
Paired synthesis reports are exploratory: timing fails
and mapped-output warnings remain unresolved. None of these results is a
full-model speedup or a validated model-accuracy claim.

The report and presentation still need author/course details and final review.
Generated model fixtures and tool outputs are not committed; follow the
reproduction instructions and review the checkpoint license before sharing
derived model artifacts.
