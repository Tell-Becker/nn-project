#!/usr/bin/env python3
"""Export a checkpoint-backed DeiT-Tiny attention projection W8A8 fixture."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deit_tiny_quantization import (
    fixed_point_multiplier,
    linear_int32_reference,
    quantize_asymmetric_int8,
    quantize_asymmetric_int8_with_params,
    quantize_symmetric_weights_per_channel,
    quantized_linear_to_float,
)


DEFAULT_CHECKPOINT = "facebook/deit-tiny-patch16-224"


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_images(image_paths, synthetic_count, seed):
    from PIL import Image

    images = []
    for path in image_paths:
        image_path = Path(path)
        data = image_path.read_bytes()
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        images.append(
            {
                "image": image,
                "source": str(image_path),
                "sha256": hashlib.sha256(data).hexdigest(),
                "synthetic": False,
            }
        )

    if not image_paths:
        for index in range(synthetic_count):
            generator = np.random.default_rng(seed + index)
            pixels = generator.integers(
                0, 256, size=(224, 224, 3), dtype=np.uint8
            )
            images.append(
                {
                    "image": Image.fromarray(pixels),
                    "source": f"synthetic-rgb-seed-{seed + index}",
                    "sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                    "synthetic": True,
                }
            )
    return images


def add_evaluation_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--evaluation-image", help="Image excluded from calibration.")
    group.add_argument("--evaluation-seed", type=int,
                       help="Synthetic evaluation seed excluded from calibration.")


def image_source(item):
    return {key: item[key] for key in ("source", "sha256", "synthetic")}


def load_evaluation_images(image_paths, synthetic_count, seed,
                           evaluation_image=None, evaluation_seed=None):
    if evaluation_image is not None and evaluation_seed is not None:
        raise ValueError("choose only one evaluation image or seed")
    calibration = load_images(image_paths, synthetic_count, seed)
    if not calibration:
        raise ValueError("at least one calibration image is required")
    if evaluation_image is None and evaluation_seed is None:
        return calibration, len(calibration), 0
    evaluation = (load_images([evaluation_image], 1, seed)[0] if evaluation_image is not None
                  else load_images([], 1, evaluation_seed)[0])
    pixels = (evaluation["image"].size, evaluation["image"].tobytes())
    if any((item["image"].size, item["image"].tobytes()) == pixels for item in calibration):
        raise ValueError("evaluation image duplicates a calibration image")
    return calibration + [evaluation], len(calibration), len(calibration)


def select_encoder_layer(model, layer_index):
    layers = model.base_model.encoder.layer
    if layer_index < 0 or layer_index >= len(layers):
        raise ValueError(f"layer index {layer_index} is outside 0..{len(layers) - 1}")
    return layers[layer_index]


def capture_projection_inputs(model, processor, images, torch, projection_name,
                              layer_index=0):
    try:
        layer = select_encoder_layer(model, layer_index)
        if projection_name == "attention_output":
            projection = layer.attention.output.dense
        else:
            projection = getattr(layer.attention.attention, projection_name)
    except AttributeError as error:
        raise RuntimeError(
            "The selected checkpoint does not expose the expected DeiT/ViT "
            f"encoder {projection_name} projection."
        ) from error
    captured_inputs = []
    captured_outputs = []

    def capture_input(_module, args):
        captured_inputs.append(args[0].detach().cpu().numpy())

    def capture_output(_module, _args, output):
        captured_outputs.append(output.detach().cpu().numpy())

    input_hook = projection.register_forward_pre_hook(capture_input)
    output_hook = projection.register_forward_hook(capture_output)
    try:
        with torch.inference_mode():
            for item in images:
                model_inputs = processor(images=item["image"], return_tensors="pt")
                model(**model_inputs)
    finally:
        input_hook.remove()
        output_hook.remove()

    if len(captured_inputs) != len(images) or len(captured_outputs) != len(images):
        raise RuntimeError("failed to capture the selected projection for every image")
    return projection, captured_inputs, captured_outputs


def export_fixture(args):
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
    except ImportError as error:
        raise RuntimeError(
            "Install scripts/requirements-model-export.txt to export a checkpoint."
        ) from error

    images, calibration_count, evaluation_index = load_evaluation_images(
        args.image, args.synthetic_images, args.seed, args.evaluation_image,
        args.evaluation_seed)
    model = AutoModelForImageClassification.from_pretrained(
        args.checkpoint, revision=args.revision
    )
    model.eval()
    resolved_revision = getattr(model.config, "_commit_hash", None)
    if not resolved_revision:
        raise RuntimeError(
            "The model loader did not report a resolved revision; rerun with "
            "--revision set to an immutable commit hash."
        )
    processor = AutoImageProcessor.from_pretrained(
        args.checkpoint, revision=resolved_revision
    )
    projection, captured_inputs, captured_outputs = capture_projection_inputs(
        model, processor, images, torch, args.projection, args.layer
    )

    calibration = np.concatenate(
        [value.reshape(-1, value.shape[-1])
         for value in captured_inputs[:calibration_count]], axis=0
    ).astype(np.float32)
    input_q, input_scale, input_zero_point = quantize_asymmetric_int8(calibration)
    del input_q

    weight = projection.weight.detach().cpu().numpy().astype(np.float32)
    test_input = captured_inputs[evaluation_index][0].astype(np.float32)
    if weight.shape != (192, 192) or test_input.shape != (197, 192):
        raise ValueError(
            "checkpoint projection shape differs from the expected DeiT-Tiny "
            f"{args.projection} projection: input={test_input.shape}, weight={weight.shape}"
        )

    weight_q, weight_scales = quantize_symmetric_weights_per_channel(weight)
    bias = (
        projection.bias.detach().cpu().numpy().astype(np.float32)
        if projection.bias is not None
        else np.zeros(weight.shape[0], dtype=np.float32)
    )
    accumulator_scales = np.float32(input_scale) * weight_scales
    bias_q_float = np.rint(
        bias.astype(np.float64) / accumulator_scales.astype(np.float64)
    )
    limits = np.iinfo(np.int32)
    if (
        not np.isfinite(bias_q_float).all()
        or np.any(bias_q_float < limits.min)
        or np.any(bias_q_float > limits.max)
    ):
        raise OverflowError("quantized projection bias does not fit in signed INT32")
    bias_q = bias_q_float.astype(np.int32)

    test_input_q = quantize_asymmetric_int8_with_params(
        test_input, input_scale, int(input_zero_point)
    )
    accumulators = linear_int32_reference(
        test_input_q, weight_q, bias_q, input_zero_point
    )
    requant_multipliers = []
    requant_shifts = []
    for scale in accumulator_scales:
        multiplier, shift = fixed_point_multiplier(float(scale))
        requant_multipliers.append(multiplier)
        requant_shifts.append(shift)
    requant_multipliers = np.asarray(requant_multipliers, dtype=np.int32)
    requant_shifts = np.asarray(requant_shifts, dtype=np.uint8)
    output_quantized = quantized_linear_to_float(
        accumulators, input_scale, weight_scales
    )
    output_float = captured_outputs[evaluation_index][0].astype(np.float32)
    error = np.abs(output_quantized - output_float)

    from transformers import __version__ as transformers_version

    metadata = {
        "checkpoint": args.checkpoint,
        "checkpoint_revision": resolved_revision,
        "model_type": model.config.model_type,
        "operator": (
            f"deit.encoder.layer.{args.layer}.attention.output.dense"
            if args.projection == "attention_output"
            else f"deit.encoder.layer.{args.layer}.attention.attention.{args.projection}"
        ),
        "operator_shape": {
            "tokens": int(test_input.shape[0]),
            "input_features": int(weight.shape[1]),
            "output_features": int(weight.shape[0]),
        },
        "quantization": {
            "weights": "symmetric INT8, per output channel, range [-127, 127]",
            "activations": "asymmetric signed INT8, per tensor, range [-128, 127]",
            "rounding": "nearest, ties to even (NumPy rint)",
            "accumulator": "signed INT32; activation zero-point correction applied",
            "bias": "quantized per output channel to input_scale * weight_scale",
            "requantization": (
                "per-output-channel signed INT32 multiplier and 0..31 shift "
                "for Xrequant8"
            ),
        },
        "activation_calibration": {
            "image_count": calibration_count,
            "pixel_inputs_synthetic": all(item["synthetic"] for item in images[:calibration_count]),
            "sources": [image_source(item) for item in images[:calibration_count]],
            "method": f"min/max over captured layer-{args.layer} {args.projection} inputs",
        },
        "evaluation_source": (image_source(images[evaluation_index])
                              if evaluation_index else None),
        "preprocessing": json_safe(processor.to_dict()),
        "input_scale": float(input_scale),
        "input_zero_point": int(input_zero_point),
        "requantization_parameters": {
            "per_output_channel": True,
            "multipliers": requant_multipliers.tolist(),
            "shifts": requant_shifts.astype(np.uint32).tolist(),
            "zero_points": [0] * len(requant_multipliers),
        },
        "maximum_absolute_output_error": float(error.max()),
        "mean_absolute_output_error": float(error.mean()),
        "reference": (
            f"Original checkpoint {args.projection} projection on the evaluation input"
        ),
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers_version,
            "numpy": np.__version__,
        },
        "license_note": "Check the checkpoint model card before redistribution.",
    }
    metadata_json = json.dumps(metadata, indent=2, sort_keys=True) + "\n"

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if evaluation_index:
        extra["output_calibration"] = np.stack(
            [value[0].astype(np.float32) for value in captured_outputs[:calibration_count]])
    np.savez_compressed(
        output_path,
        input_q=test_input_q,
        weight_q=weight_q,
        bias_q=bias_q,
        input_scale=np.asarray(input_scale, dtype=np.float32),
        input_zero_point=np.asarray(input_zero_point, dtype=np.int32),
        weight_scales=weight_scales,
        accumulators=accumulators,
        requant_multipliers=requant_multipliers,
        requant_shifts=requant_shifts,
        output_quantized=output_quantized,
        output_float_reference=output_float,
        metadata_json=np.asarray(metadata_json),
        **extra,
    )
    output_path.with_suffix(".json").write_text(metadata_json, encoding="utf-8")
    print(
        f"Exported {metadata['operator']} from {args.checkpoint}@{resolved_revision}\n"
        f"Fixture: {output_path}\n"
        f"Metadata: {output_path.with_suffix('.json')}\n"
        f"Max absolute output error: {metadata['maximum_absolute_output_error']:.6g}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--projection", choices=("query", "key", "value", "attention_output"),
        default="query",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Model revision; its resolved immutable commit is recorded in metadata.",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Calibration/evaluation image; repeat to use multiple images.",
    )
    parser.add_argument(
        "--synthetic-images",
        type=int,
        default=4,
        help="Number of deterministic synthetic images when --image is omitted.",
    )
    parser.add_argument("--seed", type=int, default=20261017)
    add_evaluation_arguments(parser)
    parser.add_argument("--layer", type=int, default=0,
                        help="Zero-based encoder layer index.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(f"build/deit_tiny_layer{args.layer}_{args.projection}_w8a8.npz")
    if args.layer < 0:
        parser.error("--layer must be non-negative")
    if args.synthetic_images < 1:
        parser.error("--synthetic-images must be positive")
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must have an .npz extension")
    return args


if __name__ == "__main__":
    export_fixture(parse_args())
