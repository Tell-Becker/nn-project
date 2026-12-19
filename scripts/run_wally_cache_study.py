#!/usr/bin/env python3
"""Compare two CV-Wally D-cache sizes using a verified workload ELF."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime


ROOT = Path(__file__).resolve().parent.parent
SETTINGS = {
    "DCACHE_SUPPORTED": "1",
    "DCACHE_NUMWAYS": "32'd1",
    "DCACHE_LINELENINBITS": "32'd512",
}
SIZES = (1024, 4096)
WORKLOADS = {
    "projection": {
        "target": "wally-cache-study-bench",
        "elf": "projection_cache_X1",
        "description": "synthetic 16 x 192 by 192 x 192 projection, Xqmac8",
        "pass_pattern": r"Projection passed: 16 x 192 by 192 x 192; 589824 MACs; checksum (-?\d+)",
    },
    "attention-qk": {
        "target": "wally-cache-attention-study-bench",
        "elf": "attention_cache_X1",
        "description": "synthetic 3 x (16 x 64 by 64 x 197) attention QK, Xqmac8",
        "pass_pattern": r"Attention QK passed: 3 heads, 16 x 64 by 64 x 197; 605184 MACs; checksum (-?\d+)",
    },
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_config(base, wally, size):
    content = base.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"").decode()
    for name, value in {**SETTINGS, "DCACHE_WAYSIZEINBYTES": f"32'd{size}"}.items():
        pattern = rf"(?m)^(localparam\s+(?:logic\s+)?{name}\s*=\s*)[^;]+;"
        content, count = re.subn(pattern, rf"\g<1>{value};", content)
        if count != 1:
            raise ValueError(f"Expected one {name} assignment in {base}, found {count}")
    config_name = f"nn_dcache{size}_sync1_rv64imc"
    content = f"// Derived by run_wally_cache_study.py; D-cache size {size} bytes\n" + content
    target = wally / "config" / "deriv" / config_name / "config.vh"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_text() != content:
        raise FileExistsError(f"Refusing to overwrite an existing different configuration: {target}")
    if not target.exists():
        target.write_text(content)
    return config_name, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS, nargs="?", default="projection")
    workload = WORKLOADS[parser.parse_args().workload]
    if not os.environ.get("WALLY") or not os.environ.get("RISCV"):
        raise ValueError("Set WALLY and RISCV to the CV-Wally and RISC-V toolchain directories")
    wally = Path(os.environ["WALLY"]).resolve(strict=True)
    riscv = Path(os.environ["RISCV"]).resolve(strict=True)
    env = os.environ.copy()
    env["WALLY"], env["RISCV"] = str(wally), str(riscv)
    env["PATH"] = f"{wally / 'bin'}:{riscv / 'bin'}:{env.get('PATH', '')}"
    base = wally / "config" / "deriv" / "nocache_sync1_rv64imc" / "config.vh"
    if not base.is_file():
        raise FileNotFoundError(f"Missing base config {base}; generate the Wally derivatives first")

    configs = [generate_config(base, wally, size) for size in SIZES]
    subprocess.run(["make", "-C", str(ROOT / "src" / "test_mac"), workload["target"]],
                   env=env, check=True)
    elf = ROOT / "build" / "wally-projection" / workload["elf"]
    run_dir = ROOT / "build" / "wally-cache-study" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    records = []
    for size, (name, config) in zip(SIZES, configs):
        uart = run_dir / f"{name}.uart.log"
        simulator_log = run_dir / f"{name}.simulator.log"
        command = [
            sys.executable, str(wally / "bin" / "wsim"), name,
            "--elf", str(elf), "--sim", "verilator",
            "--args", f"+UART_LOG=1 +UART_LOG_FILE={uart}",
        ]
        print(f"Running {name}; simulator output: {simulator_log}", flush=True)
        with simulator_log.open("w") as stream:
            subprocess.run(command, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)
        if not uart.is_file():
            raise RuntimeError(f"No UART log for {name}; inspect {simulator_log}")
        text = uart.read_text().replace("\r", "")
        passed = re.search(workload["pass_pattern"], text)
        cycles = re.search(r"Kernel cycles: ([1-9]\d*)", text)
        instret = re.search(r"Kernel retired instructions: ([1-9]\d*)", text)
        if not (passed and cycles and instret):
            raise RuntimeError(f"Missing passing results for {name}; inspect {uart} and {simulator_log}")
        record = {
            "configuration": name,
            "dcache_bytes": size,
            "config_sha256": digest(config),
            "cycles": int(cycles.group(1)),
            "retired_instructions": int(instret.group(1)),
            "checksum": int(passed.group(1)),
            "uart_sha256": digest(uart),
        }
        records.append(record)
        print(json.dumps(record), flush=True)

    if records[0]["checksum"] != records[1]["checksum"]:
        raise RuntimeError("Cache configurations produced different checksums")
    if records[0]["retired_instructions"] != records[1]["retired_instructions"]:
        raise RuntimeError("Cache configurations retired different instruction counts")
    result = {
        "benchmark": workload["description"],
        "base_config_sha256": digest(base),
        "elf_sha256": digest(elf),
        "dcache_ways": 1,
        "dcache_line_bytes": 64,
        "icache": "disabled",
        "measurement": "rdcycle and rdinstret around the kernel call",
        "results": records,
    }
    output = run_dir / "results.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
