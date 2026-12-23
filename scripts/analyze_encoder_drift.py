#!/usr/bin/env python3
"""Compare integer encoder boundaries using a host-side floating-point suffix."""

import argparse
import json
from pathlib import Path

import numpy as np

from deit_tiny_quantization import quantize_asymmetric_int8_with_params
from export_deit_tiny_w8a8 import (
    add_evaluation_arguments, image_source, json_safe, load_evaluation_images,
)
from prepare_encoder_baremetal import load_chain
from prepare_model_head import intermediate_logit_diagnostics


def dequantize_boundary(values, scale, zero_point):
    values = np.asarray(values)
    if values.shape != (197, 192) or values.dtype != np.int8:
        raise ValueError("encoder boundary must be a 197x192 INT8 array")
    if not np.isfinite(scale) or scale <= 0 or not -128 <= zero_point <= 127:
        raise ValueError("invalid encoder boundary quantization parameters")
    return (values.astype(np.float32) - zero_point) * np.float32(scale)


def validate_embedding(embedding, first_block):
    metadata = json.loads(str(embedding["metadata_json"]))
    block_metadata = json.loads(str(first_block["metadata_json"]))
    keys = ("checkpoint", "checkpoint_revision", "sources", "preprocessing")
    if (metadata["layer_index"] != -1 or
            any(metadata[key] != block_metadata[key] for key in keys) or
            metadata.get("evaluation_source") != block_metadata.get("evaluation_source")):
        raise ValueError("embedding provenance differs from the encoder")
    if (not np.array_equal(embedding["output"], first_block["input"]) or
            float(embedding["output_scale"]) != float(first_block["input_scale"]) or
            int(embedding["output_zero_point"]) != int(first_block["input_zero_point"])):
        raise ValueError("embedding output differs from the encoder input")


def run_suffix(model, hidden, first_layer):
    for layer in model.base_model.encoder.layer[first_layer:]:
        hidden = layer(hidden)
        if isinstance(hidden, tuple):
            hidden = hidden[0]
    return model.classifier(model.base_model.layernorm(hidden)[:, 0, :])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Previously generated full-model fixture directory.")
    parser.add_argument("--output", type=Path, required=True,
                        help="New JSON output; existing files are rejected.")
    parser.add_argument("--synthetic-images", type=int, default=1)
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--seed", type=int, default=20261017)
    add_evaluation_arguments(parser)
    args = parser.parse_args()
    if args.synthetic_images < 1:
        parser.error("--synthetic-images must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    directory = args.model_dir
    blocks = load_chain([directory / f"layer{i}" / "block_output.npz" for i in range(12)])
    with np.load(directory / "model_input_output.npz", allow_pickle=False) as archive:
        embedding = {key: archive[key] for key in archive.files}
    validate_embedding(embedding, blocks[0])
    metadata = json.loads(str(embedding["metadata_json"]))
    images, calibration_count, evaluation_index = load_evaluation_images(
        args.image, args.synthetic_images, args.seed, args.evaluation_image,
        args.evaluation_seed)
    sources = [image_source(item) for item in images[:calibration_count]]
    evaluation_source = image_source(images[evaluation_index]) if evaluation_index else None
    if sources != metadata["sources"] or evaluation_source != metadata.get("evaluation_source"):
        raise ValueError("evaluation or calibration inputs differ from the fixture")
    model = AutoModelForImageClassification.from_pretrained(
        metadata["checkpoint"], revision=metadata["checkpoint_revision"])
    model.eval()
    processor = AutoImageProcessor.from_pretrained(
        metadata["checkpoint"], revision=metadata["checkpoint_revision"])
    if json_safe(processor.to_dict()) != metadata["preprocessing"]:
        raise ValueError("checkpoint preprocessing differs from the fixture")

    captured = []

    def capture(_module, _inputs, output):
        if isinstance(output, tuple):
            output = output[0]
        captured.append(output.detach().cpu().clone())

    hooks = [model.base_model.embeddings.register_forward_hook(capture)]
    hooks.extend(layer.register_forward_hook(capture)
                 for layer in model.base_model.encoder.layer)
    try:
        with torch.inference_mode():
            processed = processor(images=images[evaluation_index]["image"], return_tensors="pt")
            reference = model(**processed).logits.detach().cpu().numpy()[0]
    finally:
        for hook in hooks:
            hook.remove()
    if len(captured) != 13 or reference.shape != (1000,):
        raise ValueError("unexpected float model captures")
    head = json.loads((directory / "model_head_summary.json").read_text(encoding="utf-8"))
    if head["evaluation_source"] != image_source(images[evaluation_index]):
        raise ValueError("classifier evaluation source differs from the fixture")
    if head["float_top1"] != int(np.argmax(reference)):
        raise ValueError("float checkpoint top-1 differs from the saved classifier summary")
    boundaries = [embedding, *blocks]
    results = []
    with torch.inference_mode():
        for index, boundary in enumerate(boundaries):
            layer = index - 1
            original = captured[index]
            replay = run_suffix(model, original, index).detach().cpu().numpy()[0]
            if not np.allclose(replay, reference, rtol=1e-4, atol=1e-5):
                raise ValueError(f"float suffix replay differs at boundary {layer}")
            integer = dequantize_boundary(boundary["output"], float(boundary["output_scale"]),
                                          int(boundary["output_zero_point"]))
            float_boundary = original.numpy()[0]
            if float_boundary.shape != integer.shape:
                raise ValueError(f"unexpected float boundary shape at layer {layer}")
            difference = np.abs(integer.astype(np.float64) - float_boundary.astype(np.float64))
            hybrid = run_suffix(model, torch.from_numpy(integer[None]), index)
            diagnostics = intermediate_logit_diagnostics(hybrid.cpu().numpy()[0], reference)
            result = {
                "boundary": "embedding" if layer < 0 else f"layer{layer}",
                "activation_mean_absolute_error": float(difference.mean()),
                "activation_max_absolute_error": float(difference.max()),
                "hybrid_float_suffix": diagnostics,
            }
            if layer >= 0:
                integer_input = dequantize_boundary(
                    boundary["input"], float(boundary["input_scale"]),
                    int(boundary["input_zero_point"]))
                replacement = model.base_model.encoder.layer[layer](
                    torch.from_numpy(integer_input[None]))
                if isinstance(replacement, tuple):
                    replacement = replacement[0]
                replacement = replacement.cpu().numpy()[0]
                replacement_quantized = quantize_asymmetric_int8_with_params(
                    replacement, float(boundary["output_scale"]),
                    int(boundary["output_zero_point"]))
                replacement_float = dequantize_boundary(
                    replacement_quantized, float(boundary["output_scale"]),
                    int(boundary["output_zero_point"]))
                replacement_logits = run_suffix(
                    model, torch.from_numpy(replacement_float[None]), index)
                result["float_layer_same_integer_input"] = {
                    "quantized_output_hybrid": intermediate_logit_diagnostics(
                        replacement_logits.cpu().numpy()[0], reference),
                    "mean_absolute_output_difference": float(np.abs(
                        integer.astype(np.float64) - replacement_float.astype(np.float64)
                    ).mean()),
                }
            results.append(result)
    summary = {
        "checkpoint": metadata["checkpoint"],
        "checkpoint_revision": metadata["checkpoint_revision"],
        "calibration_sources": sources,
        "evaluation_source": image_source(images[evaluation_index]),
        "float_top1": int(np.argmax(reference)),
        "integer_top1": head["integer_top1"],
        "boundaries": results,
        "method": ("At each boundary, dequantize the generated integer output, then run "
                   "the remaining checkpoint layers, final normalization and classifier "
                   "in host floating point. Replay of each original float boundary must "
                   "match the original float logits. For each layer, a float replacement "
                   "is also run on the same integer input, quantized to that layer's "
                   "calibration parameters, then followed by the same float suffix."),
        "limitations": ("Hybrid host diagnostics, not bare-metal inference or a cycle "
                        "measurement. Boundary interventions do not prove which earlier "
                        "operation caused a prediction change; unlabeled inputs are not accuracy."),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(summary, out, indent=2)
        out.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
