#!/usr/bin/env python3
"""Build and run an integer DeiT-Tiny model from saved encoder captures."""

import argparse
from pathlib import Path
import subprocess
import sys

from export_deit_tiny_w8a8 import add_evaluation_arguments, load_evaluation_images


ROOT = Path(__file__).resolve().parent.parent


def run(command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run([str(value) for value in command], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory; existing paths are rejected.")
    parser.add_argument("--synthetic-images", type=int, default=1)
    parser.add_argument("--image", action="append", default=[],
                        help="The same calibration images used for the captures.")
    parser.add_argument("--seed", type=int, default=20261017)
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    if args.synthetic_images < 1:
        parser.error("--synthetic-images must be positive")
    load_evaluation_images(args.image, args.synthetic_images, args.seed,
                           args.evaluation_image, args.evaluation_seed)
    captures = args.captures_dir.resolve()
    for layer in range(12):
        for name in ("block", "query", "key", "value", "attention_output"):
            path = captures / f"layer{layer}" / f"{name}.npz"
            if not path.is_file():
                parser.error(f"missing capture: {path}")
    output = args.output_dir.resolve()
    if any(char.isspace() for char in str(output)):
        parser.error("output path cannot contain whitespace (Makefile limitation)")
    output.mkdir(parents=True, exist_ok=False)
    python = sys.executable
    image_args = ["--synthetic-images", args.synthetic_images, "--seed", args.seed]
    for image in args.image:
        image_args.extend(("--image", image))
    if args.evaluation_image is not None:
        image_args.extend(("--evaluation-image", args.evaluation_image))
    elif args.evaluation_seed is not None:
        image_args.extend(("--evaluation-seed", args.evaluation_seed))
    run([python, "scripts/prepare_model_input.py", "--block", captures / "layer0/block.npz",
         "--output-dir", output, *image_args])
    previous = output / "model_input_output.npz"
    outputs = []
    for layer in range(12):
        source = captures / f"layer{layer}"
        destination = output / f"layer{layer}"
        run([python, "scripts/prepare_block_baremetal.py", "--block", source / "block.npz",
             "--query", source / "query.npz", "--key", source / "key.npz",
             "--value", source / "value.npz", "--attention-output",
             source / "attention_output.npz", "--output-dir", destination,
             "--runtime-input", "--previous-output", previous])
        previous = destination / "block_output.npz"
        outputs.append(previous)
    command = [python, "scripts/prepare_encoder_baremetal.py"]
    for path in outputs:
        command.extend(("--block-output", path))
    command.extend(("--output", output / "encoder_fixture.h"))
    run(command)
    run([python, "scripts/prepare_model_head.py", "--encoder-output", previous,
         "--output-dir", output, *image_args])
    run(["make", "-C", "src/test_mac", "checkpoint-model-test", f"ENCODER_DIR={output}"])
    print(f"Model artifacts: {output}", flush=True)


if __name__ == "__main__":
    main()
