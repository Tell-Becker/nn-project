"""Integer reference operations for a checkpoint-backed Transformer block."""

import math
import numpy as np

from deit_tiny_quantization import (
    fixed_point_multiplier,
    linear_int32_reference,
    quantize_asymmetric_int8_with_params,
    quantize_symmetric_weights_per_channel,
)

FRACTION_BITS = 20
FRACTION_SCALE = 1 << FRACTION_BITS


def fixed_coefficients(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("fixed-point coefficients must be finite")
    scaled = np.rint(values * FRACTION_SCALE)
    limits = np.iinfo(np.int32)
    if np.any(scaled < limits.min) or np.any(scaled > limits.max):
        raise OverflowError("fixed-point coefficient does not fit INT32")
    return scaled.astype(np.int32)


def round_away(values, shift=FRACTION_BITS):
    values = np.asarray(values, dtype=np.int64)
    magnitude = np.abs(values)
    rounded = (magnitude + (1 << (shift - 1))) >> shift if shift else magnitude
    return np.where(values < 0, -rounded, rounded)


def layernorm_parameters(gamma, beta, input_scale, output_scale, epsilon, width):
    if not all(np.isfinite(v) and v > 0 for v in (input_scale, output_scale, epsilon)):
        raise ValueError("layernorm scales and epsilon must be finite and positive")
    gamma = np.asarray(gamma)
    beta = np.asarray(beta)
    if gamma.shape != (width,) or beta.shape != (width,):
        raise ValueError("layernorm parameters must match the feature width")
    epsilon_term = max(1, math.ceil(epsilon * width * width / (input_scale * input_scale)))
    if epsilon_term > np.iinfo(np.int64).max:
        raise OverflowError("layernorm epsilon term does not fit INT64")
    return (fixed_coefficients(gamma / output_scale),
            fixed_coefficients(beta / output_scale), epsilon_term)


def integer_layernorm(values, gamma_q, beta_q, epsilon_term, output_zero_point):
    values = np.asarray(values)
    if values.ndim != 2 or values.dtype != np.int8 or values.shape[1] == 0:
        raise ValueError("layernorm input must be a non-empty rank-2 INT8 array")
    width = values.shape[1]
    gamma_q, beta_q = np.asarray(gamma_q), np.asarray(beta_q)
    if gamma_q.shape != (width,) or beta_q.shape != (width,):
        raise ValueError("layernorm coefficients must match the feature width")
    if epsilon_term < 1 or not -128 <= output_zero_point <= 127:
        raise ValueError("invalid layernorm epsilon or output zero point")
    centered = values.astype(np.int64) * width - values.astype(np.int64).sum(
        axis=1, keepdims=True
    )
    variances = (centered * centered).sum(axis=1) // width + epsilon_term
    divisors = np.array([math.isqrt(int(x)) for x in variances], dtype=np.int64)[:, None]
    product = centered * gamma_q.astype(np.int64)
    normalized = np.where(product < 0, -(np.abs(product) // divisors),
                          np.abs(product) // divisors)
    result = round_away(normalized + beta_q.astype(np.int64)) + output_zero_point
    return np.clip(result, -128, 127).astype(np.int8)


def residual_add(left, right, left_scale, left_zero, right_scale, right_zero,
                 output_scale, output_zero):
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.dtype != np.int8 or right.dtype != np.int8:
        raise ValueError("residual inputs must be same-shaped INT8 arrays")
    if not all(np.isfinite(v) and v > 0 for v in (left_scale, right_scale, output_scale)):
        raise ValueError("residual scales must be finite and positive")
    if any(not -128 <= z <= 127 for z in (left_zero, right_zero, output_zero)):
        raise ValueError("residual zero points must fit INT8")
    coefficients = fixed_coefficients([left_scale / output_scale, right_scale / output_scale])
    total = ((left.astype(np.int64) - left_zero) * int(coefficients[0]) +
             (right.astype(np.int64) - right_zero) * int(coefficients[1]))
    result = np.clip(round_away(total) + output_zero, -128, 127).astype(np.int8)
    return result, coefficients


def gelu_table(input_scale, input_zero, output_scale, output_zero):
    if not all(np.isfinite(v) and v > 0 for v in (input_scale, output_scale)):
        raise ValueError("GELU scales must be finite and positive")
    values = (np.arange(-128, 128, dtype=np.float64) - input_zero) * input_scale
    result = np.array([0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))
                       for x in values], dtype=np.float32)
    return quantize_asymmetric_int8_with_params(result, output_scale, output_zero)


def linear_fixture(inputs, weights, bias, input_scale, input_zero, output_scale,
                   output_zero):
    weights_q, weight_scales = quantize_symmetric_weights_per_channel(weights)
    scales = input_scale * weight_scales.astype(np.float64)
    quantized_bias = np.rint(np.asarray(bias, dtype=np.float64) / scales)
    limits = np.iinfo(np.int32)
    if (not np.isfinite(quantized_bias).all() or np.any(quantized_bias < limits.min) or
            np.any(quantized_bias > limits.max)):
        raise OverflowError("linear bias does not fit INT32")
    quantized_bias = quantized_bias.astype(np.int32)
    accumulators = linear_int32_reference(inputs, weights_q, quantized_bias, input_zero)
    offsets = (quantized_bias.astype(np.int64) -
               input_zero * weights_q.astype(np.int64).sum(axis=1))
    if np.any(offsets < limits.min) or np.any(offsets > limits.max):
        raise OverflowError("linear offset does not fit INT32")
    multipliers, shifts = zip(*(fixed_point_multiplier(float(scale) / output_scale)
                                 for scale in scales))
    multipliers = np.asarray(multipliers, dtype=np.int32)
    shifts = np.asarray(shifts, dtype=np.uint8)
    product = accumulators.astype(np.int64) * multipliers.astype(np.int64)
    rounded = np.empty_like(product)
    for channel, shift in enumerate(shifts):
        rounded[:, channel] = round_away(product[:, channel], int(shift))
    expected = np.clip(rounded + output_zero, -128, 127).astype(np.int8)
    return {"weights": weights_q, "offsets": offsets.astype(np.int32),
            "multipliers": multipliers, "shifts": shifts, "expected": expected,
            "zero_point": int(output_zero)}
