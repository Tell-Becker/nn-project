#!/usr/bin/env python3
"""Prepare an integer final LayerNorm and classifier fixture."""

import argparse
import json
from pathlib import Path

import numpy as np

from block_integer import integer_layernorm, layernorm_parameters, linear_fixture, round_away
from deit_tiny_quantization import quantize_asymmetric_int8
from export_deit_tiny_w8a8 import (
    add_evaluation_arguments, image_source, json_safe, load_evaluation_images,
)
from prepare_query_projection_baremetal import write_array


def classifier_preclamp(normalized, head, zero_point):
    accumulators = (normalized.astype(np.int64) @ head["weights"].astype(np.int64).T +
                    head["offsets"].astype(np.int64))
    products = accumulators * head["multipliers"].astype(np.int64)
    rounded = np.empty_like(products)
    for channel, shift in enumerate(head["shifts"]):
        rounded[:, channel] = round_away(products[:, channel], int(shift))
    result = rounded + zero_point
    if not np.array_equal(np.clip(result, -128, 127).astype(np.int8), head["expected"]):
        raise ValueError("unclipped classifier output differs from integer reference")
    return result


def logit_diagnostics(integer_logits, float_logits, scale, zero_point, preclamp_logits):
    integer_logits = np.asarray(integer_logits)
    float_logits = np.asarray(float_logits)
    preclamp_logits = np.asarray(preclamp_logits)
    if (integer_logits.ndim != 1 or integer_logits.size < 2 or
            integer_logits.dtype != np.int8 or float_logits.shape != integer_logits.shape or
            preclamp_logits.shape != integer_logits.shape or
            not np.issubdtype(preclamp_logits.dtype, np.integer)):
        raise ValueError("expected matching one-dimensional INT8, float and preclamp logits")
    if not np.isfinite(float_logits).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError("logits and positive output scale must be finite")
    if not isinstance(zero_point, (int, np.integer)) or not -128 <= zero_point <= 127:
        raise ValueError("output zero point must be an INT8 integer")
    if not np.array_equal(np.clip(preclamp_logits, -128, 127).astype(np.int8), integer_logits):
        raise ValueError("preclamp logits do not match INT8 logits")
    integer_values = (integer_logits.astype(np.float64) - zero_point) * scale
    float_values = float_logits.astype(np.float64)
    integer_top = int(np.argmax(integer_logits))
    float_top = int(np.argmax(float_values))
    integer_second = np.max(np.delete(integer_values, integer_top))
    float_second = np.max(np.delete(float_values, float_top))
    return {
        "output_scale": float(scale),
        "output_zero_point": int(zero_point),
        "integer_top1_tie_count": int(np.count_nonzero(integer_logits == integer_logits[integer_top])),
        "integer_top1_margin": float(integer_values[integer_top] - integer_second),
        "float_top1_margin": float(float_values[float_top] - float_second),
        "integer_logit_at_integer_top1": float(integer_values[integer_top]),
        "integer_logit_at_float_top1": float(integer_values[float_top]),
        "float_logit_at_integer_top1": float(float_values[integer_top]),
        "float_logit_at_float_top1": float(float_values[float_top]),
        "int8_lower_boundary_count": int(np.count_nonzero(integer_logits == -128)),
        "int8_upper_boundary_count": int(np.count_nonzero(integer_logits == 127)),
        "clipped_below_int8": int(np.count_nonzero(preclamp_logits < -128)),
        "clipped_above_int8": int(np.count_nonzero(preclamp_logits > 127)),
        "preclamp_top1": int(np.argmax(preclamp_logits)),
    }


def intermediate_logit_diagnostics(logits, reference):
    logits = np.asarray(logits, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if logits.ndim != 1 or logits.size < 2 or logits.shape != reference.shape:
        raise ValueError("expected matching one-dimensional diagnostic logits")
    if not np.isfinite(logits).all() or not np.isfinite(reference).all():
        raise ValueError("diagnostic logits must be finite")
    error = np.abs(logits - reference)
    return {"top1": int(np.argmax(logits)),
            "mean_absolute_logit_error": float(error.mean()),
            "max_absolute_logit_error": float(error.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic-images", type=int, default=1)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--seed", type=int, default=20261017)
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    if args.synthetic_images < 1:
        parser.error("--synthetic-images must be positive")

    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    with np.load(args.encoder_output, allow_pickle=False) as archive:
        values = archive["output"]
        input_scale = float(archive["output_scale"])
        input_zero = int(archive["output_zero_point"])
        metadata = json.loads(str(archive["metadata_json"]))
    if metadata["layer_index"] != 11 or values.shape != (197, 192) or values.dtype != np.int8:
        raise ValueError("classifier requires an INT8 layer-11 encoder output")
    images, calibration_count, evaluation_index = load_evaluation_images(
        args.image, args.synthetic_images, args.seed, args.evaluation_image,
        args.evaluation_seed)
    sources = [image_source(item) for item in images[:calibration_count]]
    evaluation_source = image_source(images[evaluation_index]) if evaluation_index else None
    if sources != metadata["sources"] or evaluation_source != metadata.get("evaluation_source"):
        raise ValueError("input images do not match the encoder calibration")
    model = AutoModelForImageClassification.from_pretrained(
        metadata["checkpoint"], revision=metadata["checkpoint_revision"])
    model.eval()
    processor = AutoImageProcessor.from_pretrained(
        metadata["checkpoint"], revision=metadata["checkpoint_revision"])
    if json_safe(processor.to_dict()) != metadata["preprocessing"]:
        raise ValueError("preprocessing does not match the encoder capture")
    norm_values = []
    logits = []

    def capture(_module, _inputs, output):
        norm_values.append(output.detach().cpu().numpy()[0, 0].astype(np.float32))

    hook = model.base_model.layernorm.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            for image in images:
                result = model(**processor(images=image["image"], return_tensors="pt"))
                logits.append(result.logits.detach().cpu().numpy()[0].astype(np.float32))
    finally:
        hook.remove()
    if len(norm_values) != len(images) or np.stack(logits).shape != (len(images), 1000):
        raise ValueError("unexpected classifier capture dimensions")
    _, norm_scale, norm_zero = quantize_asymmetric_int8(np.stack(norm_values[:calibration_count]))
    _, logits_scale, logits_zero = quantize_asymmetric_int8(np.stack(logits[:calibration_count]))
    norm = model.base_model.layernorm
    gamma = norm.weight.detach().cpu().numpy().astype(np.float32)
    beta = norm.bias.detach().cpu().numpy().astype(np.float32)
    norm_gamma, norm_beta, epsilon = layernorm_parameters(
        gamma, beta, input_scale, float(norm_scale), float(norm.eps), 192)
    normalized = integer_layernorm(values[:1], norm_gamma, norm_beta, epsilon, int(norm_zero))
    classifier = model.classifier
    weights = classifier.weight.detach().cpu().numpy().astype(np.float32)
    bias = classifier.bias.detach().cpu().numpy().astype(np.float32)
    head = linear_fixture(normalized, weights, bias, float(norm_scale), int(norm_zero),
                          float(logits_scale), int(logits_zero))
    result = head["expected"]
    error = np.abs((result.astype(np.float64) - int(logits_zero)) * float(logits_scale)
                   - logits[evaluation_index])
    with torch.inference_mode():
        encoder_float = (values[:1].astype(np.float32) - input_zero) * input_scale
        norm_float = (normalized.astype(np.float32) - int(norm_zero)) * float(norm_scale)
        hybrid_encoder = classifier(norm(torch.from_numpy(encoder_float))).cpu().numpy()[0]
        hybrid_norm = classifier(torch.from_numpy(norm_float)).cpu().numpy()[0]
    reference_logits = logits[evaluation_index]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "model_head_fixture.h").open("w", encoding="ascii") as out:
        out.write("#ifndef MODEL_HEAD_FIXTURE_H\n#define MODEL_HEAD_FIXTURE_H\n")
        for name, value in (("HEAD_NORM_ZERO", norm_zero), ("HEAD_EPSILON", epsilon),
                            ("HEAD_LOGITS_ZERO", logits_zero)):
            out.write(f"#define {name} ({int(value)})\n")
        for name, array, c_type in (
            ("head_norm_gamma", norm_gamma, "int32_t"),
            ("head_norm_beta", norm_beta, "int32_t"),
            ("head_weights", head["weights"], "int8_t"),
            ("head_offsets", head["offsets"], "int32_t"),
            ("head_multipliers", head["multipliers"], "int32_t"),
            ("head_shifts", head["shifts"], "uint8_t"),
            ("head_expected", result, "int8_t"),
        ):
            write_array(out, c_type, name, array, aligned=name == "head_weights")
        out.write("#endif\n")
    summary = {"integer_top1": int(np.argmax(result[0])),
               "float_top1": int(np.argmax(logits[evaluation_index])),
               "logit_diagnostics": logit_diagnostics(
                   result[0], logits[evaluation_index], float(logits_scale), int(logits_zero),
                   classifier_preclamp(normalized, head, int(logits_zero))[0]),
               "float_head_on_integer_encoder": intermediate_logit_diagnostics(
                   hybrid_encoder, reference_logits),
               "float_classifier_on_integer_norm": intermediate_logit_diagnostics(
                   hybrid_norm, reference_logits),
               "evaluation_source": image_source(images[evaluation_index]),
               "mean_absolute_logit_error": float(error.mean()),
               "max_absolute_logit_error": float(error.max()),
               "checksum": int(result.astype(np.int64).sum()),
               "evaluation": ("separate evaluation image" if evaluation_index else
                              "first calibration image, not held-out")}
    (args.output_dir / "model_head_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
