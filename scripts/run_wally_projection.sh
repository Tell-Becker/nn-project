#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
benchmark="${1:-projection}"
variants=(X1 B1)

case "$benchmark" in
    projection)
        make_target="wally-projection-bench"
        elf_prefix="projection"
        pass_pattern="Projection passed:"
        ;;
    projection-cpi)
        make_target="wally-projection-cpi-bench"
        elf_prefix="projection_cpi"
        pass_pattern="Projection passed:"
        ;;
    attention-qk)
        make_target="wally-attention-qk-bench"
        elf_prefix="attention_qk"
        pass_pattern="Attention QK passed:"
        ;;
    quantized)
        make_target="wally-quantized-projection-bench"
        elf_prefix="quantized"
        pass_pattern="Quantized projection passed:"
        variants=(X1 X2)
        ;;
    checkpoint-query)
        make_target="wally-checkpoint-query-bench"
        elf_prefix="query"
        pass_pattern="Checkpoint query passed:"
        variants=(X2 X1 B1)
        ;;
    *)
        printf 'Usage: %s [projection|projection-cpi|attention-qk|quantized|checkpoint-query]\n' "$0" >&2
        exit 2
        ;;
esac

if [[ -z "${WALLY:-}" || -z "${RISCV:-}" ]]; then
    printf 'Set WALLY and RISCV to the CV-Wally and RISC-V toolchain directories.\n' >&2
    exit 2
fi

export WALLY RISCV
export PATH="$WALLY/bin:$RISCV/bin:$PATH"

for tool in riscv64-unknown-elf-gcc verilator python3 perl; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'Required tool not found on PATH: %s\n' "$tool" >&2
        exit 2
    fi
done
if ! verilator --version >/dev/null 2>&1; then
    printf 'Verilator failed its version check; inspect VERILATOR_ROOT and PATH.\n' >&2
    exit 2
fi

config="$WALLY/config/deriv/nocache_sync1_rv64imc/config.vh"
if [[ ! -f "$config" ]]; then
    (cd "$WALLY" && perl "$WALLY/bin/derivgen.pl")
fi
if [[ ! -f "$config" ]]; then
    printf 'Missing %s after derivation. Check config/derivlist.txt.\n' \
        "$config" >&2
    exit 2
fi

make -C "$repo_root/src/test_mac" "$make_target"

run_id="$(date +%Y%m%d_%H%M%S)"
for variant in "${variants[@]}"; do
    elf="$repo_root/build/wally-projection/${elf_prefix}_$variant"
    log="$repo_root/build/wally-projection/${benchmark}_${variant}_nocache_${run_id}.log"
    printf '\n=== %s %s: nocache_sync1_rv64imc ===\n' \
        "$benchmark" "$variant"
    python3 "$WALLY/bin/wsim" nocache_sync1_rv64imc \
        --elf "$elf" --sim verilator \
        --args "+UART_LOG=1 +UART_LOG_FILE=$log"
    if [[ ! -s "$log" ]] ||
            ! grep -Fq "$pass_pattern" "$log" ||
            ! grep -Eq 'Kernel cycles: [0-9]+' "$log"; then
        printf 'Wally did not report a passing benchmark and kernel cycle count; inspect %s.\n' \
            "$log" >&2
        exit 1
    fi
    if [[ "$benchmark" == projection-cpi ]] &&
            ! grep -Eq 'Kernel retired instructions: [1-9][0-9]*' "$log"; then
        printf 'Wally did not report a nonzero retired-instruction count; inspect %s.\n' \
            "$log" >&2
        exit 1
    fi
    printf 'UART result (%s):\n' "$log"
    tr -d '\r' < "$log" | grep -E 'Configuration:|Kernel cycles:|Kernel retired instructions:|passed:'
done
