#ifndef QUANTIZED_PROJECTION_KERNEL_H
#define QUANTIZED_PROJECTION_KERNEL_H

#include "custom_isa.h"
#include "custom_isa_ref.h"

_Static_assert(FEATURES % 8 == 0, "projection rows must be 8-byte aligned");

static inline void run_quantized_linear(
    const int8_t *activations, const int8_t *weights, const int32_t *offsets,
    const int32_t *multipliers, const uint8_t *shifts,
    const uint64_t *parameters, int8_t zero_point, int input_features,
    int output_features, int8_t *output)
{
    /* Each row is 8-byte aligned and FEATURES is a multiple of eight. */
    activations = __builtin_assume_aligned(activations, 8);
    weights = __builtin_assume_aligned(weights, 8);
    for (int token = 0; token < TOKENS; ++token) {
        for (int channel = 0; channel < output_features; ++channel) {
            uint64_t accumulator = (uint64_t)(int64_t)offsets[channel];
#if defined(USE_SCALAR_MAC)
            for (int k = 0; k < input_features; ++k)
                accumulator += (uint64_t)(
                    (int64_t)activations[token * input_features + k] *
                    weights[channel * input_features + k]);
#else
            for (int k = 0; k < input_features; k += 8) {
                uint64_t input, weight;
                __builtin_memcpy(&input, &activations[token * input_features + k], 8);
                __builtin_memcpy(&weight, &weights[channel * input_features + k], 8);
                accumulator = xqmac8_execute(accumulator, input, weight);
            }
#endif
#if defined(USE_XREQUANT8)
            output[token * output_features + channel] =
                (int8_t)xrequant8_execute((int32_t)accumulator,
                                           parameters[channel]);
#else
            output[token * output_features + channel] = xrequant8_reference(
                (int32_t)accumulator, multipliers[channel], shifts[channel],
                zero_point);
#endif
        }
    }
}

static inline void run_quantized_projection(
    const int8_t *activations, const int8_t *weights, const int32_t *offsets,
    const int32_t *multipliers, const uint8_t *shifts,
    const uint64_t *parameters, int8_t zero_point, int8_t *output)
{
    run_quantized_linear(activations, weights, offsets, multipliers, shifts,
                         parameters, zero_point, FEATURES, FEATURES, output);
}

#endif
