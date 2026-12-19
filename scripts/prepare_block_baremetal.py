#!/usr/bin/env python3
"""Prepare an integer layer-0 block fixture from matching checkpoint captures."""

import argparse
import json
from pathlib import Path

import numpy as np

from block_integer import (
    gelu_table, integer_layernorm, layernorm_parameters, linear_fixture, residual_add,
)
from deit_tiny_quantization import (
    linear_int32_reference, quantize_asymmetric_int8,
)
from prepare_attention_baremetal import (
    attention_context, attention_scores, integer_softmax, load_fixtures,
    load_output_fixture, requantize_context, write_attention_fixture,
)
from prepare_query_projection_baremetal import build_fixture, write_array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("block", "query", "key", "value", "attention-output", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    paths = (args.query, args.key, args.value)
    _, identity = load_fixtures(paths)
    output_arrays = load_output_fixture(args.attention_output, identity)
    with np.load(args.block, allow_pickle=False) as archive:
        block = {key: archive[key] for key in archive.files}
    meta = json.loads(str(block["metadata_json"]))
    block_identity = (meta["checkpoint"], meta["checkpoint_revision"],
                      meta["sources"], meta["preprocessing"])
    if block_identity != identity[:4]:
        raise ValueError("block and attention checkpoint, preprocessing, or inputs differ")

    def calibration(name):
        _, scale, zero = quantize_asymmetric_int8(block[name])
        return float(scale), int(zero)

    input_scale, input_zero = calibration("block_input")
    block_input = quantize_asymmetric_int8(block["block_input"])[0][0]
    norm1_scale, norm1_zero = identity[4:]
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
                   block["block_output"][0])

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
            ("block_input", block_input, "int8_t"),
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
        for name, fixture in (("mlp1", mlp1), ("mlp2", mlp2)):
            for field, c_type in (("weights", "int8_t"), ("offsets", "int32_t"),
                                  ("multipliers", "int32_t"), ("shifts", "uint8_t"),
                                  ("expected", "int8_t")):
                write_array(out, c_type, f"{name}_{field}", fixture[field],
                            aligned=field == "weights")
        out.write("#endif\n")
    summary = {"checkpoint": meta["checkpoint"], "revision": meta["checkpoint_revision"],
               "inputs": meta["sources"],
               "calibration": ("block activation scales use all supplied images; "
                               "attention projection output scales use the first image"),
               "evaluation": "first synthetic calibration image, not held-out accuracy",
               "output_scale": output_scale, "output_zero_point": output_zero,
               "output_checksum": int(output.astype(np.int64).sum()),
               "mean_absolute_error": float(error.mean()), "max_absolute_error": float(error.max())}
    (args.output_dir / "block_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
