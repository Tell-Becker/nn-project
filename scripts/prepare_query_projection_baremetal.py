#!/usr/bin/env python3
"""Prepare an ignored bare-metal fixture from an exported Q, K, or V projection."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from deit_tiny_quantization import (
    fixed_point_multiplier,
    linear_int32_reference,
    quantize_asymmetric_int8,
)


def build_fixture(arrays):
    shapes = {
        "input_q": ((197, 192), np.dtype("int8")),
        "weight_q": ((192, 192), np.dtype("int8")),
        "bias_q": ((192,), np.dtype("int32")),
        "accumulators": ((197, 192), np.dtype("int32")),
        "weight_scales": ((192,), np.dtype("float32")),
        "input_scale": ((), np.dtype("float32")),
        "input_zero_point": ((), np.dtype("int32")),
        "output_float_reference": ((197, 192), np.dtype("float32")),
    }
    for key, (shape, dtype) in shapes.items():
        value = arrays[key]
        if value.shape != shape or value.dtype != dtype:
            raise ValueError(f"{key}: expected {shape} {dtype}, got {value.shape} {value.dtype}")

    input_scale = float(arrays["input_scale"])
    scales = arrays["weight_scales"]
    reference = arrays["output_float_reference"]
    if not np.isfinite(input_scale) or input_scale <= 0:
        raise ValueError("input scale must be finite and positive")
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("weight scales must be finite and positive")
    if not np.isfinite(reference).all():
        raise ValueError("float reference contains non-finite values")

    input_zero_point = int(arrays["input_zero_point"])
    if not -128 <= input_zero_point <= 127:
        raise ValueError("input zero point must fit in signed INT8")
    accumulators = linear_int32_reference(
        arrays["input_q"], arrays["weight_q"], arrays["bias_q"],
        input_zero_point,
    )
    if not np.array_equal(accumulators, arrays["accumulators"]):
        raise ValueError("fixture accumulators do not match inputs, weights and bias")

    if "metadata_json" in arrays:
        metadata = json.loads(str(arrays["metadata_json"]))
        if metadata.get("evaluation_source") is not None:
            if "output_calibration" not in arrays:
                raise ValueError("held-out fixture requires separate output calibration")
            count = len(metadata["activation_calibration"]["sources"])
            if arrays["output_calibration"].ndim != 3 or arrays["output_calibration"].shape[0] != count:
                raise ValueError("projection calibration capture count differs from metadata")
    calibration = arrays.get("output_calibration", reference)
    if (calibration.dtype != np.float32 or calibration.ndim not in (2, 3) or
            calibration.shape[-2:] != reference.shape or calibration.size == 0 or
            not np.isfinite(calibration).all()):
        raise ValueError("invalid projection output calibration")
    _, output_scale, output_zero_point = quantize_asymmetric_int8(calibration)
    multipliers, shifts = zip(*[
        fixed_point_multiplier(input_scale * float(scale) / float(output_scale))
        for scale in scales
    ])
    multipliers = np.asarray(multipliers, dtype=np.int32)
    shifts = np.asarray(shifts, dtype=np.uint8)
    product = accumulators.astype(np.int64) * multipliers.astype(np.int64)
    magnitude = np.abs(product)
    rounded = np.empty_like(product)
    for channel, shift in enumerate(shifts):
        shift = int(shift)
        if shift:
            rounded[:, channel] = (
                magnitude[:, channel] + (1 << (shift - 1))
            ) >> shift
        else:
            rounded[:, channel] = magnitude[:, channel]
    rounded = np.where(product < 0, -rounded, rounded)
    expected = np.clip(rounded + int(output_zero_point), -128, 127).astype(np.int8)

    offsets = (
        arrays["bias_q"].astype(np.int64)
        - input_zero_point * arrays["weight_q"].astype(np.int64).sum(axis=1)
    )
    limits = np.iinfo(np.int32)
    if np.any(offsets < limits.min) or np.any(offsets > limits.max):
        raise OverflowError("corrected bias does not fit in signed INT32")

    dequantized = (
        expected.astype(np.float64) - int(output_zero_point)
    ) * float(output_scale)
    error = np.abs(dequantized - reference.astype(np.float64))
    return {
        "input": arrays["input_q"],
        "weights": arrays["weight_q"],
        "offsets": offsets.astype(np.int32),
        "multipliers": multipliers,
        "shifts": shifts,
        "expected": expected,
        "output_zero_point": int(output_zero_point),
        "summary": {
            "input_zero_point": input_zero_point,
            "output_zero_point": int(output_zero_point),
            "output_scale": float(output_scale),
            "output_calibration": ("min/max of calibration projection outputs"
                                   if "output_calibration" in arrays else
                                   "min/max of this fixture's float projection output"),
            "max_absolute_error": float(error.max()),
            "mean_absolute_error": float(error.mean()),
            "output_checksum": int(expected.astype(np.int64).sum()),
        },
    }


def write_array(stream, c_type, name, values, aligned=False):
    alignment = " __attribute__((aligned(8)))" if aligned else ""
    flat = values.reshape(-1)
    stream.write(f"static const {c_type} {name}[{flat.size}]{alignment} = {{\n")
    for start in range(0, flat.size, 16):
        line = ", ".join(str(int(x)) for x in flat[start:start + 16])
        stream.write(f"    {line},\n")
    stream.write("};\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.fixture, allow_pickle=False) as arrays:
        fixture = build_fixture(arrays)
        metadata = json.loads(str(arrays["metadata_json"]))
    summary = fixture["summary"]
    operator = metadata["operator"]
    prefix = "deit.encoder.layer.0.attention.attention."
    projection = operator.removeprefix(prefix)
    if not operator.startswith(prefix) or projection not in ("query", "key", "value"):
        raise ValueError(f"unsupported projection operator: {operator}")
    summary["operator"] = operator
    summary["checkpoint"] = metadata["checkpoint"]
    summary["checkpoint_revision"] = metadata["checkpoint_revision"]
    summary["calibration_inputs_synthetic"] = metadata["activation_calibration"][
        "pixel_inputs_synthetic"
    ]
    summary["fixture_sha256"] = hashlib.sha256(args.fixture.read_bytes()).hexdigest()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "query_fixture.h").open("w", encoding="ascii") as out:
        out.write("#ifndef QUERY_FIXTURE_H\n#define QUERY_FIXTURE_H\n\n")
        out.write(f'#define FIXTURE_PROJECTION_NAME "{projection}"\n')
        out.write(f"#define FIXTURE_OUTPUT_ZERO_POINT ({fixture['output_zero_point']})\n")
        for key, c_type in [
            ("input", "int8_t"), ("weights", "int8_t"),
            ("offsets", "int32_t"), ("multipliers", "int32_t"),
            ("shifts", "uint8_t"), ("expected", "int8_t"),
        ]:
            write_array(out, c_type, "fixture_" + key, fixture[key],
                        aligned=key in ("input", "weights"))
        out.write("#endif\n")
    (args.output_dir / "query_fixture.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
