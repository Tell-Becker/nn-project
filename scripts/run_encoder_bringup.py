#!/usr/bin/env python3
"""Export, build and test a checkpoint-backed integer encoder in Spike."""

import argparse
from pathlib import Path
import subprocess
import sys

from export_deit_tiny_w8a8 import add_evaluation_arguments, load_evaluation_images


ROOT = Path(__file__).resolve().parent.parent
REVISION = "b3428f18dcc7b543470d07f14b4a4157815d1880"


def run(command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(value) for value in command], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New, empty output directory; existing paths are rejected.")
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--synthetic-images", type=int, default=1)
    parser.add_argument("--image", action="append", default=[],
                        help="Calibration/evaluation image; may be repeated.")
    parser.add_argument("--seed", type=int, default=20261017)
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    if not 1 <= args.layers <= 12:
        parser.error("--layers must be between 1 and 12")
    if args.synthetic_images < 1:
        parser.error("--synthetic-images must be positive")
    load_evaluation_images(args.image, args.synthetic_images, args.seed,
                           args.evaluation_image, args.evaluation_seed)
    output = args.output_dir.resolve()
    if any(char.isspace() for char in str(output)):
        parser.error("output path cannot contain whitespace (Makefile limitation)")
    output.mkdir(parents=True, exist_ok=False)
    python = sys.executable
    captures = []
    for layer in range(args.layers):
        directory = output / f"layer{layer}"
        directory.mkdir()
        common = ["--revision", REVISION, "--layer", layer, "--synthetic-images",
                  args.synthetic_images, "--seed", args.seed]
        for image in args.image:
            common.extend(("--image", image))
        if args.evaluation_image is not None:
            common.extend(("--evaluation-image", args.evaluation_image))
        elif args.evaluation_seed is not None:
            common.extend(("--evaluation-seed", args.evaluation_seed))
        for projection in ("query", "key", "value", "attention_output"):
            run([python, "scripts/export_deit_tiny_w8a8.py", *common,
                 "--projection", projection, "--output", directory / f"{projection}.npz"])
        run([python, "scripts/export_deit_tiny_block.py", *common,
             "--output", directory / "block.npz"])
        command = [python, "scripts/prepare_block_baremetal.py",
                   "--block", directory / "block.npz",
                   "--query", directory / "query.npz",
                   "--key", directory / "key.npz",
                   "--value", directory / "value.npz",
                   "--attention-output", directory / "attention_output.npz",
                   "--output-dir", directory, "--runtime-input"]
        if captures:
            command.extend(("--previous-output", captures[-1]))
        run(command)
        captures.append(directory / "block_output.npz")
    command = [python, "scripts/prepare_encoder_baremetal.py"]
    for capture in captures:
        command.extend(("--block-output", capture))
    command.extend(("--output", output / "encoder_fixture.h"))
    run(command)
    run(["make", "-C", "src/test_mac", "checkpoint-encoder-test",
         f"ENCODER_DIR={output}",
         f"ENCODER_LAYERS={' '.join(str(i) for i in range(args.layers))}"])
    print(f"Encoder artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
