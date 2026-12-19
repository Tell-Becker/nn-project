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
