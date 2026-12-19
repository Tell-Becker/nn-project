#!/usr/bin/env python3
"""Prepare an integer block fixture from matching checkpoint captures."""

import argparse
import json
from pathlib import Path

import numpy as np

from block_integer import (
    gelu_table, integer_layernorm, layernorm_parameters, linear_fixture, residual_add,
)
from deit_tiny_quantization import (
    linear_int32_reference, quantize_asymmetric_int8,
    quantize_asymmetric_int8_with_params,
)
from prepare_attention_baremetal import (
    attention_context, attention_scores, integer_softmax, load_fixtures,
    load_output_fixture, requantize_context, write_attention_fixture,
)
from prepare_query_projection_baremetal import build_fixture, write_array


def load_chained_input(path, metadata, input_scale, input_zero, shape):
    with np.load(path, allow_pickle=False) as archive:
        previous = archive["output"]
        previous_scale = float(archive["output_scale"])
        previous_zero = int(archive["output_zero_point"])
        previous_meta = json.loads(str(archive["metadata_json"]))
    identity_keys = ("checkpoint", "checkpoint_revision", "sources", "preprocessing")
    if any(previous_meta[key] != metadata[key] for key in identity_keys):
        raise ValueError("previous block checkpoint, preprocessing, or inputs differ")
    if previous_meta.get("evaluation_source") != metadata.get("evaluation_source"):
        raise ValueError("previous block evaluation input differs")
    if previous_meta["layer_index"] != metadata.get("layer_index", 0) - 1:
        raise ValueError("previous block must be the immediately preceding layer")
    if previous.shape != shape or previous.dtype != np.int8:
        raise ValueError("previous block output shape or dtype differs")
    return requantize_context(previous, previous_scale, previous_zero,
                              input_scale, input_zero)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("block", "query", "key", "value", "attention-output", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--previous-output", type=Path,
                        help="Integer output fixture from the immediately preceding layer.")
    parser.add_argument("--runtime-input", action="store_true",
                        help="Generate a writable block input for runtime chaining.")
    args = parser.parse_args()
    if (args.previous_output and args.previous_output.resolve() ==
            (args.output_dir / "block_output.npz").resolve()):
        raise ValueError("previous block output must not be overwritten")
    with np.load(args.block, allow_pickle=False) as archive:
        block = {key: archive[key] for key in archive.files}
    meta = json.loads(str(block["metadata_json"]))
    layer_index = meta.get("layer_index", 0)
    if not isinstance(layer_index, int) or isinstance(layer_index, bool) or layer_index < 0:
        raise ValueError("block layer index must be a non-negative integer")
    paths = (args.query, args.key, args.value)
    _, identity = load_fixtures(paths, layer_index)
    output_arrays = load_output_fixture(args.attention_output, identity, layer_index)
    block_identity = (meta["checkpoint"], meta["checkpoint_revision"],
                      meta["sources"], meta["preprocessing"])
    if block_identity != identity[:4]:
        raise ValueError("block and attention checkpoint, preprocessing, or inputs differ")
    if meta.get("evaluation_source") != identity[6]:
        raise ValueError("block and attention evaluation inputs differ")
    calibration_count = len(meta["sources"])
    evaluation_index = calibration_count if meta.get("evaluation_source") is not None else 0
    expected_count = calibration_count + (evaluation_index != 0)
    if calibration_count < 1 or block["block_input"].shape[0] != expected_count:
        raise ValueError("block calibration and evaluation capture counts differ")

    def calibration(name):
        _, scale, zero = quantize_asymmetric_int8(block[name][:calibration_count])
        return float(scale), int(zero)

    input_scale, input_zero = calibration("block_input")
    if args.previous_output:
        block_input = load_chained_input(
            args.previous_output, meta, input_scale, input_zero,
            block["block_input"][evaluation_index].shape)
    else:
        block_input = quantize_asymmetric_int8_with_params(
            block["block_input"][evaluation_index], input_scale, input_zero)
    norm1_scale, norm1_zero = identity[4:6]
    calibrated_norm1 = calibration("norm1")
    if not np.isclose(calibrated_norm1[0], norm1_scale, rtol=1e-6) or calibrated_norm1[1] != norm1_zero:
        raise ValueError("block norm1 calibration differs from projection input calibration")
    norm1_g, norm1_b, norm1_eps = layernorm_parameters(
        block["norm1_gamma"], block["norm1_beta"], input_scale, norm1_scale,
        meta["norm1_epsilon"], 192)
    norm1 = integer_layernorm(block_input, norm1_g, norm1_b, norm1_eps, norm1_zero)
    fixtures = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["input_q"] = norm1
        arrays["accumulators"] = linear_int32_reference(
            norm1, arrays["weight_q"], arrays["bias_q"], int(arrays["input_zero_point"]))
        fixtures.append(build_fixture(arrays))
    scores = attention_scores(fixtures[0]["expected"], fixtures[1]["expected"],
                              fixtures[0]["output_zero_point"], fixtures[1]["output_zero_point"])
    score_scale = fixtures[0]["summary"]["output_scale"] * fixtures[1]["summary"]["output_scale"]
    probabilities, lut, softmax_multiplier, softmax_shift = integer_softmax(scores, score_scale, 64)
    context = attention_context(probabilities, fixtures[2]["expected"],
                                fixtures[2]["output_zero_point"])
    output_input, conversion_multiplier, conversion_shift = requantize_context(
        context, fixtures[2]["summary"]["output_scale"], fixtures[2]["output_zero_point"],
        float(output_arrays["input_scale"]), int(output_arrays["input_zero_point"]))
    output_arrays["input_q"] = output_input
    output_arrays["accumulators"] = linear_int32_reference(
        output_input, output_arrays["weight_q"], output_arrays["bias_q"],
        int(output_arrays["input_zero_point"]))
    attention = build_fixture(output_arrays)
    residual1_scale, residual1_zero = calibration("residual1")
    residual1, residual1_coeff = residual_add(
        block_input, attention["expected"], input_scale, input_zero,
        attention["summary"]["output_scale"], attention["output_zero_point"],
        residual1_scale, residual1_zero)
    norm2_scale, norm2_zero = calibration("norm2")
    norm2_g, norm2_b, norm2_eps = layernorm_parameters(
        block["norm2_gamma"], block["norm2_beta"], residual1_scale, norm2_scale,
        meta["norm2_epsilon"], 192)
    norm2 = integer_layernorm(residual1, norm2_g, norm2_b, norm2_eps, norm2_zero)
    mlp1_scale, mlp1_zero = calibration("mlp_linear1")
    mlp1 = linear_fixture(norm2, block["mlp1_weight"], block["mlp1_bias"],
                          norm2_scale, norm2_zero, mlp1_scale, mlp1_zero)
    gelu_scale, gelu_zero = calibration("gelu")
    gelu_lut = gelu_table(mlp1_scale, mlp1_zero, gelu_scale, gelu_zero)
    gelu = gelu_lut[mlp1["expected"].astype(np.int16) + 128]
    mlp2_scale, mlp2_zero = calibration("mlp_linear2")
    mlp2 = linear_fixture(gelu, block["mlp2_weight"], block["mlp2_bias"],
                          gelu_scale, gelu_zero, mlp2_scale, mlp2_zero)
    output_scale, output_zero = calibration("block_output")
    output, residual2_coeff = residual_add(
        residual1, mlp2["expected"], residual1_scale, residual1_zero,
        mlp2_scale, mlp2_zero, output_scale, output_zero)
    error = np.abs((output.astype(np.float64) - output_zero) * output_scale -
                   block["block_output"][evaluation_index])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "attention_fixture.h").open("w", encoding="ascii") as out:
        out.write("#ifndef ATTENTION_FIXTURE_H\n#define ATTENTION_FIXTURE_H\n")
        write_attention_fixture(out, fixtures, scores, probabilities, lut,
                                softmax_multiplier, softmax_shift, context, output_arrays,
                                output_input, conversion_multiplier, conversion_shift,
                                attention, mutable_input=True)
        out.write("#endif\n")
    with (args.output_dir / "block_fixture.h").open("w", encoding="ascii") as out:
        out.write("#ifndef BLOCK_FIXTURE_H\n#define BLOCK_FIXTURE_H\n")
        constants = {
            "BLOCK_INPUT_ZERO": input_zero, "NORM1_ZERO": norm1_zero,
            "NORM1_EPS": norm1_eps, "RESIDUAL1_ZERO": residual1_zero,
            "NORM2_ZERO": norm2_zero, "NORM2_EPS": norm2_eps,
            "MLP1_ZERO": mlp1_zero, "MLP2_ZERO": mlp2_zero,
            "BLOCK_OUTPUT_ZERO": output_zero,
        }
        for name, value in constants.items():
            out.write(f"#define {name} ({value})\n")
        for name, values, c_type in (
            ("norm1_gamma", norm1_g, "int32_t"), ("norm1_beta", norm1_b, "int32_t"),
            ("norm1_expected", norm1, "int8_t"),
            ("residual1_coeff", residual1_coeff, "int32_t"),
            ("residual1_expected", residual1, "int8_t"),
            ("norm2_gamma", norm2_g, "int32_t"), ("norm2_beta", norm2_b, "int32_t"),
            ("norm2_expected", norm2, "int8_t"), ("gelu_lut", gelu_lut, "int8_t"),
            ("gelu_expected", gelu, "int8_t"), ("residual2_coeff", residual2_coeff, "int32_t"),
            ("block_expected", output, "int8_t"),
        ):
            write_array(out, c_type, name, values, aligned=name == "block_input")
        if args.runtime_input:
            out.write("static int8_t block_input[TOKENS * FEATURES] "
                      "__attribute__((aligned(8)));\n")
        else:
            write_array(out, "int8_t", "block_input", block_input, aligned=True)
        for name, fixture in (("mlp1", mlp1), ("mlp2", mlp2)):
            for field, c_type in (("weights", "int8_t"), ("offsets", "int32_t"),
                                  ("multipliers", "int32_t"), ("shifts", "uint8_t"),
                                  ("expected", "int8_t")):
                write_array(out, c_type, f"{name}_{field}", fixture[field],
                            aligned=field == "weights")
        out.write("#endif\n")
    summary = {"checkpoint": meta["checkpoint"], "revision": meta["checkpoint_revision"],
               "layer_index": layer_index,
               "inputs": meta["sources"],
               "evaluation_source": meta.get("evaluation_source") or meta["sources"][0],
               "block_input": ("requantized previous integer block output"
                               if args.previous_output else "captured float-model block input"),
               "calibration": ("block activation scales use calibration images; "
                               "projection outputs use calibration captures when provided"),
               "evaluation": ("separate evaluation image" if evaluation_index else
                              "first calibration image, not held-out"),
               "output_scale": output_scale, "output_zero_point": output_zero,
               "output_checksum": int(output.astype(np.int64).sum()),
               "mean_absolute_error": float(error.mean()), "max_absolute_error": float(error.max())}
    (args.output_dir / "block_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    output_metadata = {key: meta[key] for key in
                       ("checkpoint", "checkpoint_revision", "sources", "preprocessing")}
    output_metadata["layer_index"] = layer_index
    output_metadata["evaluation_source"] = meta.get("evaluation_source")
    np.savez_compressed(args.output_dir / "block_output.npz", output=output,
                        input=block_input, input_scale=np.asarray(input_scale),
                        input_zero_point=np.asarray(input_zero),
                        output_scale=np.asarray(output_scale),
                        output_zero_point=np.asarray(output_zero),
                        metadata_json=np.asarray(json.dumps(output_metadata)))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
