#!/usr/bin/env python3
"""Export calibration activations and parameters for a DeiT-Tiny block."""

import argparse
import json
from pathlib import Path

import numpy as np

from export_deit_tiny_w8a8 import (
    DEFAULT_CHECKPOINT, add_evaluation_arguments, image_source, json_safe,
    load_evaluation_images, select_encoder_layer,
)


def export_block(args):
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    images, calibration_count, evaluation_index = load_evaluation_images(
        args.image, args.synthetic_images, args.seed, args.evaluation_image,
        args.evaluation_seed)
    model = AutoModelForImageClassification.from_pretrained(
        args.checkpoint, revision=args.revision
    )
    model.eval()
    revision = getattr(model.config, "_commit_hash", None)
    if not revision:
        raise RuntimeError("model loader did not report an immutable revision")
    processor = AutoImageProcessor.from_pretrained(args.checkpoint, revision=revision)
    layer = select_encoder_layer(model, args.layer)
    captured = {name: [] for name in (
        "block_input", "norm1", "attention_output", "norm2",
        "mlp_linear1", "gelu", "mlp_linear2", "block_output",
    )}

    def save(name):
        def hook(_module, _args, output):
            if isinstance(output, tuple):
                output = output[0]
            captured[name].append(output.detach().cpu().numpy()[0].astype(np.float32))
        return hook

    def save_input(_module, inputs):
        captured["block_input"].append(
            inputs[0].detach().cpu().numpy()[0].astype(np.float32)
        )

    hooks = [
        layer.register_forward_pre_hook(save_input),
        layer.layernorm_before.register_forward_hook(save("norm1")),
        layer.attention.output.dense.register_forward_hook(save("attention_output")),
        layer.layernorm_after.register_forward_hook(save("norm2")),
        layer.intermediate.dense.register_forward_hook(save("mlp_linear1")),
        layer.intermediate.intermediate_act_fn.register_forward_hook(save("gelu")),
        layer.output.dense.register_forward_hook(save("mlp_linear2")),
        layer.register_forward_hook(save("block_output")),
    ]
    try:
        with torch.inference_mode():
            for item in images:
                model(**processor(images=item["image"], return_tensors="pt"))
    finally:
        for hook in hooks:
            hook.remove()

    for name, values in captured.items():
        if len(values) != len(images):
            raise RuntimeError(f"failed to capture {name} for every image")
        captured[name] = np.stack(values)
    captured["residual1"] = captured["block_input"] + captured["attention_output"]
    expected_shape = (len(images), 197, 192)
    if captured["block_input"].shape != expected_shape:
        raise ValueError(f"unexpected block input shape: {captured['block_input'].shape}")
    if captured["gelu"].shape != (len(images), 197, 768):
        raise ValueError(f"unexpected MLP hidden shape: {captured['gelu'].shape}")

    def tensor(value):
        return value.detach().cpu().numpy().astype(np.float32)

    metadata = {
        "checkpoint": args.checkpoint,
        "checkpoint_revision": revision,
        "layer_index": args.layer,
        "preprocessing": json_safe(processor.to_dict()),
        "sources": [image_source(item) for item in images[:calibration_count]],
        "evaluation_source": (image_source(images[evaluation_index])
                              if evaluation_index else None),
        "norm1_epsilon": float(layer.layernorm_before.eps),
        "norm2_epsilon": float(layer.layernorm_after.eps),
        "scope": f"float layer-{args.layer} calibration captures; not inference accuracy",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, **captured,
        norm1_gamma=tensor(layer.layernorm_before.weight),
        norm1_beta=tensor(layer.layernorm_before.bias),
        norm2_gamma=tensor(layer.layernorm_after.weight),
        norm2_beta=tensor(layer.layernorm_after.bias),
        mlp1_weight=tensor(layer.intermediate.dense.weight),
        mlp1_bias=tensor(layer.intermediate.dense.bias),
        mlp2_weight=tensor(layer.output.dense.weight),
        mlp2_bias=tensor(layer.output.dense.bias),
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported layer-{args.layer} calibration fixture to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--synthetic-images", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261017)
    add_evaluation_arguments(parser)
    parser.add_argument("--layer", type=int, default=0,
                        help="Zero-based encoder layer index.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.layer < 0:
        parser.error("--layer must be non-negative")
    if args.output is None:
        args.output = Path(f"build/deit_tiny_layer{args.layer}_block.npz")
    if args.synthetic_images < 1:
        parser.error("--synthetic-images must be positive")
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must have an .npz extension")
    export_block(args)


if __name__ == "__main__":
    main()
