#ifndef BLOCK_FIXEDPOINT_H
#define BLOCK_FIXEDPOINT_H

#include <stdint.h>

static inline int8_t rounded_saturated(int64_t value, int zero)
{
    int64_t magnitude = value < 0 ? -value : value;
    int64_t rounded = (magnitude + (INT64_C(1) << 19)) >> 20;
    int64_t result = (value < 0 ? -rounded : rounded) + zero;
    if (result > INT8_MAX)
        result = INT8_MAX;
    if (result < INT8_MIN)
        result = INT8_MIN;
    return (int8_t)result;
}

static inline uint64_t block_integer_sqrt(uint64_t value)
{
    uint64_t result = 0;
    uint64_t bit = UINT64_C(1) << 62;
    while (bit > value)
        bit >>= 2;
    while (bit) {
        if (value >= result + bit) {
            value -= result + bit;
            result = (result >> 1) + bit;
        } else {
            result >>= 1;
        }
        bit >>= 2;
    }
    return result;
}

static inline void block_layernorm(const int8_t *input, const int32_t *gamma,
                                   const int32_t *beta, uint64_t epsilon,
                                   int zero, int8_t *output, int tokens, int features)
{
    for (int token = 0; token < tokens; ++token) {
        int32_t sum = 0;
        for (int i = 0; i < features; ++i)
            sum += input[token * features + i];
        uint64_t squares = 0;
        for (int i = 0; i < features; ++i) {
            int64_t centered = (int64_t)input[token * features + i] * features - sum;
            squares += (uint64_t)(centered * centered);
        }
        int64_t divisor = (int64_t)block_integer_sqrt(squares / features + epsilon);
        for (int i = 0; i < features; ++i) {
            int64_t centered = (int64_t)input[token * features + i] * features - sum;
            int64_t normalized = centered * gamma[i] / divisor + beta[i];
            output[token * features + i] = rounded_saturated(normalized, zero);
        }
    }
}

#endif
