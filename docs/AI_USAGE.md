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

Copilot assisted with the initial implementation of the checkpoint-backed DeiT-Tiny W8A8 query projection exporter and its NumPy quantization/reference tests. The project team must review the export, check the checkpoint model-card license before redistributing model artifacts, and avoid treating synthetic-input results as an accuracy claim.

On 2026-10-18, Copilot assisted with running the eight NumPy tests and exporting the layer-0 query projection from the selected checkpoint at an immutable revision. The tests passed after correcting the signed zero-point round-trip assertion and the Transformers base-model lookup. The export used synthetic calibration images; its output error is recorded as a bring-up result, not an accuracy claim.

Asked how the bare-metal flow works: Make, the ELF, and Spike.

Set up and modified src/test_mac/Makefile to build B0 (-O0) and B1 (-O2) for RV64IMC + Zicsr with separate disassemblies.

Developed the first INT8 dot-product and small matmul tests in test_mac.c, with reference versions and a boundary case.

Moved the matmul into mac_kernels.c and added a provisional DeiT-Tiny projection benchmark. Host build, RV64 build, and Spike all passed.

Added and tested the host-only Xqmac8 reference with directed and random tests.

Integrated the Xqmac8 encoding, Spike extension, and a test comparing it with the C reference.