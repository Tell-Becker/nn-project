#!/usr/bin/env python3
"""Prepare connected checkpoint attention fixtures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deit_tiny_quantization import fixed_point_multiplier, linear_int32_reference
from prepare_query_projection_baremetal import build_fixture, write_array

LUT_STEPS_PER_UNIT = 64
LUT_MAX_INDEX = 16 * LUT_STEPS_PER_UNIT
LUT_SCALE = 1 << 24


def attention_scores(query, key, query_zero_point, key_zero_point, heads=3):
    query = np.asarray(query)
    key = np.asarray(key)
    if query.ndim != 2 or query.shape != key.shape or query.dtype != np.int8 or key.dtype != np.int8:
        raise ValueError("query and key must be same-shaped rank-2 INT8 arrays")
    if heads < 1 or query.shape[1] % heads:
        raise ValueError("features must be divisible by the number of heads")
    if not -128 <= query_zero_point <= 127 or not -128 <= key_zero_point <= 127:
        raise ValueError("zero points must fit in signed INT8")
    width = query.shape[1] // heads
    result = []
    for head in range(heads):
        begin = head * width
        q = query[:, begin:begin + width].astype(np.int64) - query_zero_point
        k = key[:, begin:begin + width].astype(np.int64) - key_zero_point
        result.append(q @ k.T)
    scores = np.stack(result)
    limits = np.iinfo(np.int32)
    if np.any(scores < limits.min) or np.any(scores > limits.max):
        raise OverflowError("attention scores do not fit in signed INT32")
    return scores.astype(np.int32)


def integer_softmax(scores, score_scale, head_width):
    """Return signed INT8 relative weights with zero point -128."""
    scores = np.asarray(scores)
    if scores.ndim != 3 or scores.dtype != np.int32 or scores.shape[-1] == 0:
        raise ValueError("scores must be a non-empty rank-3 INT32 array")
    if not np.isfinite(score_scale) or score_scale <= 0 or head_width <= 0:
        raise ValueError("score scale and head width must be positive")
    multiplier, shift = fixed_point_multiplier(
        score_scale * LUT_STEPS_PER_UNIT / np.sqrt(head_width)
    )
    lut = np.rint(
        np.exp(-np.arange(LUT_MAX_INDEX + 1, dtype=np.float64) /
               LUT_STEPS_PER_UNIT) * LUT_SCALE
    ).astype(np.uint32)
    delta = scores.max(axis=-1, keepdims=True).astype(np.int64) - scores.astype(np.int64)
    product = delta * np.int64(multiplier)
    indices = ((product + (1 << (shift - 1))) >> shift) if shift else product
    weights = lut[np.minimum(indices, LUT_MAX_INDEX)].astype(np.int64)
    weights[indices > LUT_MAX_INDEX] = 0
    scaled = weights * 255
    prefix = np.cumsum(scaled, axis=-1)
    probabilities = ((prefix + LUT_SCALE // 2) // LUT_SCALE -
                     (prefix - scaled + LUT_SCALE // 2) // LUT_SCALE)
    return (probabilities - 128).astype(np.int8), lut, multiplier, shift


def attention_context(probabilities, values, value_zero_point):
    probabilities = np.asarray(probabilities)
    values = np.asarray(values)
    if (probabilities.ndim != 3 or probabilities.dtype != np.int8 or
            probabilities.shape[0] == 0 or probabilities.shape[2] == 0 or
            values.ndim != 2 or values.dtype != np.int8 or
            probabilities.shape[2] != values.shape[0] or
            values.shape[1] % probabilities.shape[0]):
        raise ValueError("invalid probability or value shape/dtype")
    if not -128 <= value_zero_point <= 127:
        raise ValueError("value zero point must fit in signed INT8")
    if np.any(probabilities.max(axis=-1) != 127):
        raise ValueError("each probability row must include a maximum weight of 255")
    width = values.shape[1] // probabilities.shape[0]
    context = np.empty((probabilities.shape[1], values.shape[1]), dtype=np.int8)
    for head in range(probabilities.shape[0]):
        start = head * width
        p = probabilities[head].astype(np.int64) + 128
        v = values[:, start:start + width].astype(np.int64) - value_zero_point
        sums = p.sum(axis=-1, keepdims=True)
        multipliers = ((1 << 31) + sums // 2) // sums
        product = (p @ v) * multipliers
        magnitude = np.abs(product)
        rounded = (magnitude + (1 << 30)) >> 31
        signed = np.where(product < 0, -rounded, rounded)
        context[:, start:start + width] = np.clip(
            signed + value_zero_point, -128, 127
        ).astype(np.int8)
    return context


def requantize_context(context, source_scale, source_zero_point,
                       target_scale, target_zero_point):
    context = np.asarray(context)
    if context.dtype != np.int8 or context.ndim != 2:
        raise ValueError("context must be a rank-2 INT8 array")
    if (not np.isfinite(source_scale) or source_scale <= 0 or
            not np.isfinite(target_scale) or target_scale <= 0):
        raise ValueError("context scales must be finite and positive")
    if not -128 <= source_zero_point <= 127 or not -128 <= target_zero_point <= 127:
        raise ValueError("context zero points must fit in signed INT8")
    multiplier, shift = fixed_point_multiplier(source_scale / target_scale)
    product = (context.astype(np.int64) - source_zero_point) * multiplier
    magnitude = np.abs(product)
    rounded = ((magnitude + (1 << (shift - 1))) >> shift) if shift else magnitude
    result = np.where(product < 0, -rounded, rounded) + target_zero_point
    return np.clip(result, -128, 127).astype(np.int8), multiplier, shift


def load_output_fixture(path, identity, layer_index=0):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(arrays["metadata_json"]))
    if metadata["operator"] != f"deit.encoder.layer.{layer_index}.attention.output.dense":
        raise ValueError(f"{path}: expected attention output projection")
    output_identity = (
        metadata["checkpoint"], metadata["checkpoint_revision"],
        metadata["activation_calibration"]["sources"], metadata["preprocessing"],
    )
    if output_identity != identity[:4]:
        raise ValueError(f"{path}: checkpoint, preprocessing, or calibration inputs differ")
    if metadata.get("evaluation_source") != (identity[6] if len(identity) > 6 else None):
        raise ValueError(f"{path}: evaluation input differs")
    build_fixture(arrays)
    return arrays


def load_fixtures(paths, layer_index=0):
    if len(paths) != 3:
        raise ValueError("expected query, key, and value fixtures")
    fixtures = []
    common = None
    for name, path in zip(("query", "key", "value"), paths):
        with np.load(path, allow_pickle=False) as arrays:
            fixture = build_fixture(arrays)
            metadata = json.loads(str(arrays["metadata_json"]))
            identity = (
                metadata["checkpoint"], metadata["checkpoint_revision"],
                metadata["activation_calibration"]["sources"],
                metadata["preprocessing"],
                float(arrays["input_scale"]), int(arrays["input_zero_point"]),
                metadata.get("evaluation_source"),
            )
        expected_operator = f"deit.encoder.layer.{layer_index}.attention.attention.{name}"
        if metadata["operator"] != expected_operator:
            raise ValueError(f"{path}: expected operator {expected_operator}")
        if common is not None and (
            identity != common[0] or not np.array_equal(fixture["input"], common[1])
        ):
            raise ValueError(f"{path}: checkpoint, calibration, or input differs")
        common = (identity, fixture["input"])
        fixtures.append(fixture)
    return fixtures, common[0]


def write_attention_fixture(out, fixtures, scores, probabilities, lut,
                            softmax_multiplier, softmax_shift, context,
                            output_arrays, output_input, conversion_multiplier,
                            conversion_shift, output_fixture, mutable_input=False):
    if mutable_input:
        out.write("static int8_t attention_input[TOKENS * FEATURES] "
                  "__attribute__((aligned(8)));\n")
    else:
        write_array(out, "int8_t", "attention_input", fixtures[0]["input"], aligned=True)
    for name, fixture in zip(("query", "key", "value"), fixtures):
        out.write(f"#define {name.upper()}_ZERO_POINT ({fixture['output_zero_point']})\n")
        for field, c_type in (
            ("weights", "int8_t"), ("offsets", "int32_t"),
            ("multipliers", "int32_t"), ("shifts", "uint8_t"),
            ("expected", "int8_t"),
        ):
            write_array(out, c_type, f"{name}_{field}", fixture[field],
                        aligned=field == "weights")
    write_array(out, "int32_t", "attention_expected", scores)
    out.write(f"#define SOFTMAX_MULTIPLIER ({softmax_multiplier})\n")
    out.write(f"#define SOFTMAX_SHIFT ({softmax_shift})\n")
    write_array(out, "uint32_t", "softmax_lut", lut)
    write_array(out, "int8_t", "probability_expected", probabilities)
    write_array(out, "int8_t", "context_expected", context)
    out.write(f"#define OUTPUT_INPUT_ZERO_POINT ({int(output_arrays['input_zero_point'])})\n")
    out.write(f"#define OUTPUT_CONTEXT_MULTIPLIER ({conversion_multiplier})\n")
    out.write(f"#define OUTPUT_CONTEXT_SHIFT ({conversion_shift})\n")
    out.write(f"#define OUTPUT_ZERO_POINT ({output_fixture['output_zero_point']})\n")
    for field, c_type in (
        ("weights", "int8_t"), ("offsets", "int32_t"),
        ("multipliers", "int32_t"), ("shifts", "uint8_t"),
        ("expected", "int8_t"),
    ):
        write_array(out, c_type, f"output_{field}", output_fixture[field],
                    aligned=field == "weights")
    write_array(out, "int8_t", "output_input_expected", output_input)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--value", type=Path, required=True)
    parser.add_argument("--attention-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = (args.query, args.key, args.value)
    fixtures, identity = load_fixtures(paths)
    scores = attention_scores(
        fixtures[0]["expected"], fixtures[1]["expected"],
        fixtures[0]["output_zero_point"], fixtures[1]["output_zero_point"],
    )
    score_scale = (
        fixtures[0]["summary"]["output_scale"] *
        fixtures[1]["summary"]["output_scale"]
    )
    probabilities, lut, softmax_multiplier, softmax_shift = integer_softmax(
        scores, score_scale, head_width=64
    )
    context = attention_context(
        probabilities, fixtures[2]["expected"], fixtures[2]["output_zero_point"]
    )
    output_arrays = load_output_fixture(args.attention_output, identity)
    output_input, conversion_multiplier, conversion_shift = requantize_context(
        context, fixtures[2]["summary"]["output_scale"],
        fixtures[2]["output_zero_point"], float(output_arrays["input_scale"]),
        int(output_arrays["input_zero_point"]),
    )
    output_arrays["input_q"] = output_input
    output_arrays["accumulators"] = linear_int32_reference(
        output_input, output_arrays["weight_q"], output_arrays["bias_q"],
        int(output_arrays["input_zero_point"]),
    )
    output_fixture = build_fixture(output_arrays)
    float_logits = (
        scores.astype(np.float64) -
        scores.max(axis=-1, keepdims=True).astype(np.float64)
    ) * (score_scale / 8.0)
    float_weights = np.exp(float_logits)
    float_probabilities = float_weights / float_weights.sum(axis=-1, keepdims=True)
    relative_weights = probabilities.astype(np.float64) + 128
    normalized_weights = relative_weights / relative_weights.sum(axis=-1, keepdims=True)
    probability_error = np.abs(normalized_weights - float_probabilities)
    value_scale = fixtures[2]["summary"]["output_scale"]
    float_context = np.empty(context.shape, dtype=np.float64)
    for head in range(3):
        start = head * 64
        value = (fixtures[2]["expected"][:, start:start + 64].astype(np.float64) -
                 fixtures[2]["output_zero_point"]) * value_scale
        float_context[:, start:start + 64] = float_probabilities[head] @ value
    context_error = np.abs(
        (context.astype(np.float64) - fixtures[2]["output_zero_point"]) *
        value_scale - float_context
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "attention_fixture.h").open("w", encoding="ascii") as out:
        out.write("#ifndef ATTENTION_FIXTURE_H\n#define ATTENTION_FIXTURE_H\n\n")
        write_attention_fixture(
            out, fixtures, scores, probabilities, lut, softmax_multiplier,
            softmax_shift, context, output_arrays, output_input,
            conversion_multiplier, conversion_shift, output_fixture,
        )
        out.write("#endif\n")
    summary = {
        "checkpoint": identity[0],
        "checkpoint_revision": identity[1],
        "input_sources": identity[2],
        "fixtures_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in zip(
                ("query", "key", "value", "attention_output"),
                (*paths, args.attention_output),
            )
        },
        "projection_checksums": [f["summary"]["output_checksum"] for f in fixtures],
        "score_checksum": int(scores.astype(np.int64).sum()),
        "score_count": int(scores.size),
        "score_scale": score_scale,
        "probability_checksum": int(probabilities.astype(np.int64).sum()),
        "context_checksum": int(context.astype(np.int64).sum()),
        "probability_max_absolute_error": float(probability_error.max()),
        "probability_mean_absolute_error": float(probability_error.mean()),
        "context_max_absolute_error": float(context_error.max()),
        "context_mean_absolute_error": float(context_error.mean()),
        "output_input_checksum": int(output_input.astype(np.int64).sum()),
        "output_input_low_count": int(np.count_nonzero(output_input == -128)),
        "output_input_high_count": int(np.count_nonzero(output_input == 127)),
        "attention_output_checksum": output_fixture["summary"]["output_checksum"],
        "attention_output_mean_absolute_error": output_fixture["summary"]["mean_absolute_error"],
        "attention_output_max_absolute_error": output_fixture["summary"]["max_absolute_error"],
        "error_reference": "float softmax and weighted V on the same quantized Q/K/V",
        "output_error_reference": "original float checkpoint attention output on the same image",
        "scope": "Q/K/V, integer softmax, weighted V, and attention output projection",
    }
    (args.output_dir / "attention_fixture.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
