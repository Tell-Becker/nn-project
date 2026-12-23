#!/usr/bin/env python3
"""Evaluate checkpoint-backed model fixtures on distinct held-out images."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from export_deit_tiny_w8a8 import image_source, load_evaluation_images


ROOT = Path(__file__).resolve().parent.parent
MODEL_RESULT = re.compile(
    r"^Full model passed: top1 (\d+), logits checksum (-?\d+), "
    r"retired instructions (\d+)\s*$",
    re.MULTILINE,
)
BLOCK_CALIBRATION = ("block_input", "norm1", "attention_output", "norm2",
                     "mlp_linear1", "gelu", "mlp_linear2", "block_output", "residual1")
PROJECTION_CALIBRATION = ("weight_q", "bias_q", "input_scale", "input_zero_point",
                          "weight_scales", "requant_multipliers", "requant_shifts",
                          "output_calibration")


def compare_calibration(reference_path, candidate_path, count, block):
    with np.load(reference_path, allow_pickle=False) as reference, \
            np.load(candidate_path, allow_pickle=False) as candidate:
        keys = BLOCK_CALIBRATION if block else PROJECTION_CALIBRATION
        for key in keys:
            if key not in reference or key not in candidate:
                raise ValueError(f"{candidate_path}: missing calibration field {key}")
            left, right = reference[key], candidate[key]
            if block:
                if left.ndim == 0 or right.ndim == 0 or left.shape[0] != count + 1 or right.shape[0] != count + 1:
                    raise ValueError(f"{candidate_path}: invalid calibration count for {key}")
                left, right = left[:count], right[:count]
            elif key == "output_calibration" and (
                    left.ndim == 0 or right.ndim == 0 or
                    left.shape[0] != count or right.shape[0] != count):
                raise ValueError(f"{candidate_path}: invalid output calibration count")
            if not np.array_equal(left, right):
                raise ValueError(f"{candidate_path}: calibration differs in {key}")


def verify_calibration(reference, candidate, count):
    for layer in range(12):
        for name in ("block", "query", "key", "value", "attention_output"):
            path = Path(f"layer{layer}") / f"{name}.npz"
            compare_calibration(reference / path, candidate / path, count, name == "block")


def parse_model_result(log, head):
    matches = MODEL_RESULT.findall(log)
    if len(matches) != 1:
        raise ValueError(f"expected exactly one passing model result, found {len(matches)}")
    top1, checksum, instructions = map(int, matches[0])
    if top1 != head["integer_top1"] or checksum != head["checksum"]:
        raise ValueError("Spike output does not match the generated classifier reference")
    if instructions <= 0:
        raise ValueError("Spike instruction count must be positive")
    for key in ("mean_absolute_logit_error", "max_absolute_logit_error"):
        if not math.isfinite(head[key]) or head[key] < 0:
            raise ValueError(f"invalid classifier error: {key}")
    result = {"integer_top1": top1, "float_top1": head["float_top1"],
              "logits_checksum": checksum, "retired_instructions": instructions,
              "mean_absolute_logit_error": head["mean_absolute_logit_error"],
              "max_absolute_logit_error": head["max_absolute_logit_error"]}
    for key in ("logit_diagnostics", "float_head_on_integer_encoder",
                "float_classifier_on_integer_norm"):
        if key in head:
            result[key] = head[key]
    return result


def evaluation_cases(images, synthetic_count, seed, evaluation_images, evaluation_seeds):
    if bool(evaluation_images) == bool(evaluation_seeds):
        raise ValueError("provide evaluation images or evaluation seeds, but not both")
    cases = []
    seen = set()
    options = ([("--evaluation-image", value) for value in evaluation_images] if evaluation_images
               else [("--evaluation-seed", value) for value in evaluation_seeds])
    calibration_sources = None
    for option, value in options:
        samples, count, index = load_evaluation_images(
            images, synthetic_count, seed,
            evaluation_image=value if option == "--evaluation-image" else None,
            evaluation_seed=value if option == "--evaluation-seed" else None)
        item = samples[index]
        identity = hashlib.sha256(
            repr(item["image"].size).encode("ascii") + item["image"].tobytes()
        ).digest()
        if identity in seen:
            raise ValueError("duplicate decoded evaluation images")
        seen.add(identity)
        sources = [image_source(sample) for sample in samples[:count]]
        if calibration_sources is not None and sources != calibration_sources:
            raise ValueError("calibration inputs differ between cases")
        calibration_sources = sources
        cases.append((option, value, image_source(item)))
    return calibration_sources, cases


def load_labeled_manifest(path):
    path = Path(path).resolve()
    samples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(samples, list) or not samples:
        raise ValueError("evaluation manifest must be a non-empty JSON array")
    images, labels = [], []
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise ValueError(f"manifest entry {index} must be an object")
        image = sample.get("image")
        label = sample.get("label")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"manifest entry {index} needs an image path")
        if isinstance(label, bool) or not isinstance(label, int) or not 0 <= label < 1000:
            raise ValueError(f"manifest entry {index} needs an ImageNet class index 0..999")
        image_path = (path.parent / image).resolve()
        if not image_path.is_file():
            raise ValueError(f"manifest entry {index} image not found: {image_path}")
        images.append(str(image_path))
        labels.append(label)
    return images, labels


def labeled_statistics(results, labels):
    if not results or len(results) != len(labels):
        raise ValueError("labeled results and labels must have the same nonzero length")
    correct_integer = 0
    correct_float = 0
    for result, label in zip(results, labels):
        indices = (result["integer_top1"], result["float_top1"], label)
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < 1000
               for i in indices):
            raise ValueError("prediction and label indices must be integers in 0..999")
        correct_integer += result["integer_top1"] == label
        correct_float += result["float_top1"] == label
    return {
        "sample_count": len(labels),
        "integer_correct": correct_integer,
        "float_correct": correct_float,
        "integer_top1_accuracy": correct_integer / len(labels),
        "float_top1_accuracy": correct_float / len(labels),
    }


def run_logged(command, log_path):
    print(f"+ {' '.join(map(str, command))}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run([str(value) for value in command], cwd=ROOT,
                                   stdout=log, stderr=subprocess.STDOUT, check=False,
                                   env={**os.environ, "ENCODER_DEFINES": "-DUSE_XREQUANT8"})
    if completed.returncode:
        raise RuntimeError(f"command failed with exit code {completed.returncode}; see {log_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New output directory; existing paths are rejected.")
    parser.add_argument("--synthetic-images", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261017)
    parser.add_argument("--image", action="append", default=[],
                        help="Calibration image; may be repeated.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--evaluation-image", action="append", default=[])
    group.add_argument("--evaluation-seed", action="append", type=int, default=[])
    group.add_argument("--evaluation-manifest", type=Path,
                       help="JSON array of image paths and ground-truth ImageNet class indices.")
    args = parser.parse_args()
    if args.synthetic_images < 1:
        parser.error("--synthetic-images must be positive")
    try:
        labels = None
        if args.evaluation_manifest is not None:
            args.evaluation_image, labels = load_labeled_manifest(args.evaluation_manifest)
        calibration, cases = evaluation_cases(
            args.image, args.synthetic_images, args.seed,
            args.evaluation_image, args.evaluation_seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    output = args.output_dir.resolve()
    if any(char.isspace() for char in str(output)):
        parser.error("output path cannot contain whitespace (Makefile limitation)")
    output.mkdir(parents=True, exist_ok=False)
    calibration_args = ["--synthetic-images", args.synthetic_images, "--seed", args.seed]
    for image in args.image:
        calibration_args.extend(("--image", image))
    results = []
    for index, (option, value, source) in enumerate(cases):
        case_dir = output / f"case{index}"
        case_dir.mkdir()
        captures = case_dir / "captures"
        model = case_dir / "model"
        common = [*calibration_args, option, value]
        run_logged([sys.executable, "scripts/run_encoder_bringup.py",
                    "--output-dir", captures, *common], case_dir / "encoder.log")
        if index:
            verify_calibration(output / "case0" / "captures", captures, len(calibration))
        run_logged([sys.executable, "scripts/run_full_model_bringup.py",
                    "--captures-dir", captures, "--output-dir", model, *common],
                   case_dir / "model.log")
        head = json.loads((model / "model_head_summary.json").read_text(encoding="utf-8"))
        if head["evaluation_source"] != source or head["evaluation"] != "separate evaluation image":
            raise ValueError(f"{case_dir}: classifier evaluation source differs")
        result = parse_model_result((case_dir / "model.log").read_text(encoding="utf-8"), head)
        result["evaluation_source"] = source
        if labels is not None:
            result["ground_truth_class"] = labels[index]
        results.append(result)
        print(f"Case {index + 1}/{len(cases)} passed: {source['source']}", flush=True)
    summary = {
        "workload": "Checkpoint-backed DeiT-Tiny INT8 full-model fixtures",
        "variant": "X2",
        "tool": "Spike RV64IMC_Zicsr",
        "calibration_sources": calibration,
        "cross_case_calibration_verified": len(cases) > 1,
        "cases": results,
        "integer_float_top1_agreement": sum(
            result["integer_top1"] == result["float_top1"] for result in results),
        "limitations": ("One image embedded per binary; no full-model Wally cycles. "
                        "Accuracy, when labels are supplied, applies only to those images "
                        "and depends on their labels and representativeness. "
                        "Host preprocessing, calibration, fixture generation, "
                        "checking, argmax and printing are excluded from instruction counts."),
    }
    if labels is not None:
        summary["labeled_evaluation"] = labeled_statistics(results, labels)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
