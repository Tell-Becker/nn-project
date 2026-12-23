# CV-Wally implementation

`cvw-xqmac8.patch` contains the four modified IEU RTL files, the custom
instruction tests, and the no-cache benchmark configuration. It is relative
to upstream CORE-V-WALLY commit `d91e22fa4ed4c2442e4fc892b121c6050c62c5df`.
The original CV-Wally license and source headers apply. The patch excludes
generated binaries, model weights, synthesis libraries, and tool setup.

Apply it to a **fresh, clean** CV-Wally checkout at that exact revision. From
the root of this project, with `WALLY` set to the checkout:

```sh
git -C "$WALLY" switch --detach d91e22fa4ed4c2442e4fc892b121c6050c62c5df
git -C "$WALLY" apply --check "$PWD/rtl/cvw-xqmac8.patch"
git -C "$WALLY" apply "$PWD/rtl/cvw-xqmac8.patch"
```

Follow `docs/README.md` for the Wally functional tests and benchmark runner.
The checkout must also have CV-Wally's required submodules and tools installed.
The patch implements both custom instructions; it does not enable them behind a
configuration flag. Use the unpatched revision as the synthesis baseline.

## Synthesis export investigation

`cvw-synth-wrapper-diagnostics.patch` is a separate, **unvalidated diagnostic**
for the course-modified `synthDC/scripts/synth.tcl`. It saves the compiled
wrapper netlist and DDC plus wrapper design-check and area reports before the
existing flow changes the current design to the core. It does not repair
unconnected outputs, establish equivalence, or validate the hardware cost.

Use the same diagnostic on baseline and extended copies only after checking
that it applies to both course scripts, and preserve the original scripts and
runs. Compare the wrapper's output drivers with the RTL and core-only exports;
investigate all remaining warnings and timing before using area results. The
patch applies to the local course-modified script and its Tcl branches were
checked with stub commands. An initial baseline diagnostic on ws22 failed
because `SAED32` was unset; its reports are invalid. A second baseline
diagnostic with `SAED32` set completed without logged errors and reproduced
the earlier baseline's core area and timing. Its wrapper design check still
reported 6,899 unconnected ports. Both baseline and extended wrappers drive
the specific bus bits that appeared undriven in the standalone cores using
the same constants. A provisional extended-wrapper Formality run timed out
with unmatched reference registers and two reported failing comparison points.
It did not establish equivalence or complete a proof of inequivalence; see
`docs/EXPERIMENTS.md` for setup and limitations. Other warnings remain
unresolved, so the results do not validate hardware cost.
