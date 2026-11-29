"""NumPy reference helpers for the DeiT-Tiny W8A8 operator export."""

import numpy as np


def quantize_asymmetric_int8(values):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        raise ValueError("cannot quantize an empty activation tensor")
    if not np.isfinite(values).all():
        raise ValueError("activation tensor contains a non-finite value")

    minimum = min(float(values.min()), 0.0)
    maximum = max(float(values.max()), 0.0)
    if minimum == maximum:
        scale = np.float32(1.0)
        zero_point = 0
    else:
        scale = np.float32(
            max(
                (maximum - minimum) / 255.0,
                float(np.finfo(np.float32).tiny),
            )
        )
        zero_point = int(
            np.clip(np.rint(-128.0 - minimum / scale), -128, 127)
        )
    quantized = quantize_asymmetric_int8_with_params(values, scale, zero_point)
    return quantized, np.float32(scale), np.int32(zero_point)


def quantize_asymmetric_int8_with_params(values, scale, zero_point):
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        raise ValueError("cannot quantize an empty activation tensor")
    if not np.isfinite(values).all():
        raise ValueError("activation tensor contains a non-finite value")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("activation scale must be finite and positive")
    if not isinstance(zero_point, (int, np.integer)):
        raise ValueError("activation zero point must be an integer")
    if not -128 <= zero_point <= 127:
        raise ValueError("activation zero point must fit in signed INT8")
    return np.clip(
        np.rint(values / scale) + zero_point, -128, 127
    ).astype(np.int8)


def quantize_symmetric_weights_per_channel(weights):
    weights = np.asarray(weights, dtype=np.float32)
    if weights.ndim != 2 or weights.shape[0] == 0 or weights.shape[1] == 0:
        raise ValueError("weights must be a non-empty [output, input] matrix")
    if not np.isfinite(weights).all():
        raise ValueError("weight tensor contains a non-finite value")

    maxima = np.max(np.abs(weights), axis=1)
    scales = np.maximum(
        maxima / 127.0, np.finfo(np.float32).tiny
    ).astype(np.float32)
    scales[maxima == 0.0] = 1.0
    quantized = np.clip(
        np.rint(weights / scales[:, np.newaxis]), -127, 127
    ).astype(np.int8)
    return quantized, scales


def linear_int32_reference(activations, weights, bias, input_zero_point):
    activations = np.asarray(activations)
    weights = np.asarray(weights)
    bias = np.asarray(bias)
    if activations.ndim != 2 or weights.ndim != 2:
        raise ValueError("activations and weights must be rank-2 matrices")
    if activations.shape[1] != weights.shape[1]:
        raise ValueError("activation and weight input dimensions do not match")
    if bias.shape != (weights.shape[0],):
        raise ValueError("bias must have one value per output channel")
    if activations.dtype.kind not in "iu" or weights.dtype.kind not in "iu":
        raise ValueError("activations and weights must contain integer values")
    if (
        np.any(activations < -128)
        or np.any(activations > 127)
        or np.any(weights < -128)
        or np.any(weights > 127)
    ):
        raise ValueError("activations and weights must fit in signed INT8")
    if bias.dtype.kind not in "iu":
        raise ValueError("bias must contain integer values")
    bias_limits = np.iinfo(np.int32)
    if np.any(bias < bias_limits.min) or np.any(bias > bias_limits.max):
        raise ValueError("bias must fit in signed INT32")
    if not isinstance(input_zero_point, (int, np.integer)):
        raise ValueError("activation zero point must be an integer")
    if not -128 <= input_zero_point <= 127:
        raise ValueError("activation zero point must fit in signed INT8")

    accumulators = activations.astype(np.int64) @ weights.astype(np.int64).T
    accumulators -= np.int64(input_zero_point) * weights.astype(np.int64).sum(
        axis=1
    )
    accumulators += bias.astype(np.int64)
    limits = np.iinfo(np.int32)
    if np.any(accumulators < limits.min) or np.any(accumulators > limits.max):
        raise OverflowError("linear accumulator does not fit in signed INT32")
    return accumulators.astype(np.int32)


def quantized_linear_to_float(accumulators, input_scale, weight_scales):
    accumulators = np.asarray(accumulators)
    weight_scales = np.asarray(weight_scales, dtype=np.float32)
    if accumulators.ndim != 2 or weight_scales.shape != (accumulators.shape[1],):
        raise ValueError(
            "expected [rows, outputs] accumulators and one scale per output"
        )
    if accumulators.dtype.kind not in "iu":
        raise ValueError("accumulators must contain integer values")
    limits = np.iinfo(np.int32)
    if np.any(accumulators < limits.min) or np.any(accumulators > limits.max):
        raise ValueError("accumulators must fit in signed INT32")
    accumulators = accumulators.astype(np.int32)
    if not np.isfinite(input_scale) or input_scale <= 0.0:
        raise ValueError("activation scale must be finite and positive")
    if not np.isfinite(weight_scales).all() or np.any(weight_scales <= 0.0):
        raise ValueError("weight scales must be finite and positive")
    return (
        accumulators.astype(np.float32)
        * np.float32(input_scale)
        * weight_scales[np.newaxis, :]
    )


def fixed_point_multiplier(scale):
    """Convert a positive scale to round(scale * 2**shift) / 2**shift."""
    scale = np.asarray(scale, dtype=np.float64)
    if scale.ndim != 0:
        raise ValueError("fixed-point scale must be scalar")
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("fixed-point scale must be finite and positive")

    limits = np.iinfo(np.int32)
    for shift in range(31, -1, -1):
        multiplier = int(np.rint(scale * (1 << shift)))
        if limits.min <= multiplier <= limits.max:
            break
    else:
        raise OverflowError("scale cannot be represented as a signed INT32 multiplier")

    if multiplier == 0:
        raise OverflowError("fixed-point multiplier underflows to zero")
    return multiplier, shift


def fixed_point_requantize(accumulator, scale, zero_point=0):
    """Reference for Xrequant8 fixed-point rounding and saturation."""
    if not isinstance(accumulator, (int, np.integer)):
        raise ValueError("accumulator must be an integer")
    if not -2**31 <= accumulator <= 2**31 - 1:
        raise ValueError("accumulator must fit in signed INT32")
    if not isinstance(zero_point, (int, np.integer)):
        raise ValueError("zero point must be an integer")
    if not -128 <= zero_point <= 127:
        raise ValueError("zero point must fit in signed INT8")

    multiplier, shift = fixed_point_multiplier(scale)
    product = int(accumulator) * multiplier
    if shift == 0:
        rounded = product
        return int(np.clip(rounded + int(zero_point), -128, 127))
    if product >= 0:
        rounded = (product + (1 << (shift - 1))) >> shift
    else:
        magnitude = abs(product)
        rounded = -((magnitude + (1 << (shift - 1))) >> shift)
    return int(np.clip(rounded + int(zero_point), -128, 127))
