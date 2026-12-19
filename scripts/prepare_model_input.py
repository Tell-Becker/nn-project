#!/usr/bin/env python3
"""Prepare an integer patch-embedding fixture and its layer-zero input."""

import argparse
import json
from pathlib import Path

import numpy as np

from block_integer import linear_fixture, residual_add
from deit_tiny_quantization import (
    quantize_asymmetric_int8, quantize_asymmetric_int8_with_params,
)
from export_deit_tiny_w8a8 import (
    add_evaluation_arguments, image_source, json_safe, load_evaluation_images,
)
from prepare_query_projection_baremetal import write_array


def image_to_patches(pixels):
    pixels = np.asarray(pixels)
    if pixels.ndim != 4 or pixels.shape[1:] != (3, 224, 224) or pixels.shape[0] == 0:
        raise ValueError("expected non-empty NCHW 224x224 RGB images")
    return pixels.reshape(len(pixels), 3, 14, 16, 14, 16).transpose(
        0, 2, 4, 1, 3, 5).reshape(len(pixels), 196, 768)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=Path, required=True)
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

    with np.load(args.block, allow_pickle=False) as archive:
        block_input = archive["block_input"]
        meta = json.loads(str(archive["metadata_json"]))
    if meta.get("layer_index", 0) != 0:
        raise ValueError("input embedding requires a layer-zero capture")
    images, calibration_count, evaluation_index = load_evaluation_images(
        args.image, args.synthetic_images, args.seed, args.evaluation_image,
        args.evaluation_seed)
    sources = [image_source(item) for item in images[:calibration_count]]
    evaluation_source = image_source(images[evaluation_index]) if evaluation_index else None
    if sources != meta["sources"] or evaluation_source != meta.get("evaluation_source"):
        raise ValueError("input images do not match the block calibration")
    model = AutoModelForImageClassification.from_pretrained(
        meta["checkpoint"], revision=meta["checkpoint_revision"])
    model.eval()
    processor = AutoImageProcessor.from_pretrained(
        meta["checkpoint"], revision=meta["checkpoint_revision"])
    if json_safe(processor.to_dict()) != meta["preprocessing"]:
        raise ValueError("preprocessing does not match the block capture")
    embeddings = model.base_model.embeddings
    captured = []

    def capture(_module, _inputs, output):
        captured.append(output.detach().cpu().numpy()[0].astype(np.float32))

    hook = embeddings.patch_embeddings.projection.register_forward_hook(capture)
    pixels = []
    try:
        with torch.inference_mode():
            for image in images:
                processed = processor(images=image["image"], return_tensors="pt")
                pixels.append(processed["pixel_values"][0].cpu().numpy().astype(np.float32))
                model(**processed)
    finally:
        hook.remove()
    if len(captured) != len(images) or block_input.shape != (len(images), 197, 192):
        raise ValueError("unexpected embedding capture dimensions")
    pixels = np.stack(pixels)
    patches = image_to_patches(pixels)
    _, pixel_scale, pixel_zero = quantize_asymmetric_int8(patches[:calibration_count])
    patch_q = quantize_asymmetric_int8_with_params(
        patches[evaluation_index], pixel_scale, int(pixel_zero))
    patch_inputs = np.full((197, 768), int(pixel_zero), dtype=np.int8)
    patch_inputs[1:] = patch_q
    _, patch_scale, patch_zero = quantize_asymmetric_int8(np.stack(captured[:calibration_count]))
    projection = embeddings.patch_embeddings.projection
    weight = projection.weight.detach().cpu().numpy().astype(np.float32).reshape(192, 768)
    bias = projection.bias.detach().cpu().numpy().astype(np.float32)
    patch = linear_fixture(patch_inputs, weight, bias, float(pixel_scale),
                           int(pixel_zero), float(patch_scale), int(patch_zero))
    patch_output = patch["expected"].copy()
    patch_output[0] = patch_zero
    position = embeddings.position_embeddings.detach().cpu().numpy()[0].astype(np.float32).copy()
    position[0] += embeddings.cls_token.detach().cpu().numpy()[0, 0].astype(np.float32)
    float_embedding = np.zeros_like(block_input)
    float_embedding[:, 1:] = np.stack(captured).transpose(0, 2, 3, 1).reshape(
        len(images), 196, 192)
    float_embedding += position
    if not np.allclose(float_embedding, block_input, rtol=1e-5, atol=1e-6):
        raise ValueError("patch and position embeddings do not match captured block input")
    position_q, position_scale, position_zero = quantize_asymmetric_int8(position)
    _, output_scale, output_zero = quantize_asymmetric_int8(block_input[:calibration_count])
    output, coefficients = residual_add(
        patch_output, position_q, float(patch_scale), int(patch_zero),
        float(position_scale), int(position_zero), float(output_scale), int(output_zero))
    error = np.abs((output.astype(np.float64) - int(output_zero)) * float(output_scale)
                   - block_input[evaluation_index])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "model_input_fixture.h").open("w", encoding="ascii") as out:
        out.write("#ifndef MODEL_INPUT_FIXTURE_H\n#define MODEL_INPUT_FIXTURE_H\n")
        for name, value in (
            ("PIXEL_ZERO", pixel_zero), ("PATCH_ZERO", patch_zero),
            ("POSITION_ZERO", position_zero), ("EMBEDDING_ZERO", output_zero),
        ):
            out.write(f"#define {name} ({int(value)})\n")
        for name, array, c_type in (
            ("pixel_patches", patch_inputs, "int8_t"),
            ("patch_weights", patch["weights"], "int8_t"),
            ("patch_offsets", patch["offsets"], "int32_t"),
            ("patch_multipliers", patch["multipliers"], "int32_t"),
            ("patch_shifts", patch["shifts"], "uint8_t"),
            ("position_values", position_q, "int8_t"),
            ("embedding_coefficients", coefficients, "int32_t"),
            ("embedding_expected", output, "int8_t"),
        ):
            write_array(out, c_type, name, array, aligned=name in ("pixel_patches", "patch_weights"))
        out.write("#endif\n")
    output_meta = {key: meta[key] for key in
                   ("checkpoint", "checkpoint_revision", "sources", "preprocessing")}
    output_meta["layer_index"] = -1
    output_meta["evaluation_source"] = evaluation_source
    np.savez_compressed(args.output_dir / "model_input_output.npz", output=output,
                        output_scale=np.asarray(output_scale),
                        output_zero_point=np.asarray(output_zero),
                        metadata_json=np.asarray(json.dumps(output_meta)))
    summary = {"mean_absolute_error": float(error.mean()),
               "max_absolute_error": float(error.max()),
               "checksum": int(output.astype(np.int64).sum()),
               "evaluation_source": image_source(images[evaluation_index]),
               "evaluation": ("separate evaluation image" if evaluation_index else
                              "first calibration image, not held-out")}
    (args.output_dir / "model_input_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
