#include <stdint.h>
#include <stdio.h>

#if defined(BLOCK_RUNTIME)
#include "encoder_workspace.h"
#else
#define TOKENS 197
#define FEATURES 192
#define HEADS 3
#define HEAD_WIDTH (FEATURES / HEADS)
#define PADDED_TOKENS (((TOKENS + 7) / 8) * 8)
#endif
#include "quantized_projection_kernel.h"
#include "attention_fixture.h"

#if defined(BLOCK_RUNTIME)
#define attention_input encoder_attention_input
#endif

_Static_assert(HEAD_WIDTH % 8 == 0, "attention rows must be 8-byte aligned");

#if !defined(BLOCK_RUNTIME)
static int8_t projections[HEADS][TOKENS * FEATURES] __attribute__((aligned(8)));
static int8_t packed_keys[HEADS][TOKENS][HEAD_WIDTH] __attribute__((aligned(8)));
static int32_t key_sums[HEADS][TOKENS];
static int32_t scores[HEADS][TOKENS][TOKENS];
static int8_t probabilities[HEADS][TOKENS][PADDED_TOKENS] __attribute__((aligned(8)));
static int8_t packed_values[HEADS][HEAD_WIDTH][PADDED_TOKENS] __attribute__((aligned(8)));
static int8_t context[TOKENS * FEATURES];
static int8_t output_input[TOKENS * FEATURES] __attribute__((aligned(8)));
static int8_t attention_output[TOKENS * FEATURES];
#endif

struct projection_data {
    const int8_t *weights;
    const int32_t *offsets;
    const int32_t *multipliers;
    const uint8_t *shifts;
    int8_t zero_point;
};

__attribute__((noinline))
static void run_attention(void)
{
    const struct projection_data data[HEADS] = {
        {query_weights, query_offsets, query_multipliers, query_shifts, QUERY_ZERO_POINT},
        {key_weights, key_offsets, key_multipliers, key_shifts, KEY_ZERO_POINT},
        {value_weights, value_offsets, value_multipliers, value_shifts, VALUE_ZERO_POINT}
    };
    for (int p = 0; p < HEADS; ++p) {
        uint64_t parameters[FEATURES];
        for (int channel = 0; channel < FEATURES; ++channel)
            parameters[channel] = xrequant8_pack_parameters(
                data[p].multipliers[channel], data[p].shifts[channel],
                data[p].zero_point);
        run_quantized_projection(attention_input, data[p].weights, data[p].offsets,
                                 data[p].multipliers, data[p].shifts, parameters,
                                 data[p].zero_point, projections[p]);
    }

    for (int head = 0; head < HEADS; ++head) {
        for (int token = 0; token < TOKENS; ++token) {
            int32_t sum = 0;
            for (int k = 0; k < HEAD_WIDTH; ++k) {
                int8_t value = projections[1][token * FEATURES + head * HEAD_WIDTH + k];
                packed_keys[head][token][k] = value;
                sum += value;
            }
            key_sums[head][token] = sum;
        }
        for (int token = 0; token < TOKENS; ++token) {
            const int8_t *query = __builtin_assume_aligned(
                &projections[0][token * FEATURES + head * HEAD_WIDTH], 8);
            int32_t query_sum = 0;
            for (int k = 0; k < HEAD_WIDTH; ++k)
                query_sum += query[k];
            for (int other = 0; other < TOKENS; ++other) {
                const int8_t *key_row = __builtin_assume_aligned(
                    packed_keys[head][other], 8);
                /* Expand sum((q - zq) * (k - zk)) around the packed dot product. */
                int64_t correction = -(int64_t)KEY_ZERO_POINT * query_sum
                    - (int64_t)QUERY_ZERO_POINT * key_sums[head][other]
                    + (int64_t)HEAD_WIDTH * QUERY_ZERO_POINT * KEY_ZERO_POINT;
                uint64_t accumulator = (uint64_t)correction;
#if defined(USE_SCALAR_MAC)
                for (int k = 0; k < HEAD_WIDTH; ++k)
                    accumulator += (uint64_t)(
                        (int64_t)query[k] * key_row[k]);
#else
                for (int k = 0; k < HEAD_WIDTH; k += 8) {
                    uint64_t q, key;
                    __builtin_memcpy(&q, &query[k], 8);
                    __builtin_memcpy(&key, &key_row[k], 8);
                    accumulator = xqmac8_execute(accumulator, q, key);
                }
#endif
                scores[head][token][other] =
                    xrequant8_signed_int32((uint32_t)accumulator);
            }
        }
    }
}

static inline __attribute__((always_inline))
uint32_t softmax_row(const int32_t *logits, int8_t *output)
{
    int32_t maximum = logits[0];
    for (int i = 1; i < TOKENS; ++i)
        if (logits[i] > maximum)
            maximum = logits[i];
    uint32_t total = 0;
    uint64_t carry = UINT64_C(1) << 23;
    for (int i = 0; i < TOKENS; ++i) {
        uint64_t difference = (uint64_t)((int64_t)maximum - logits[i]);
        uint64_t index = difference * (uint64_t)SOFTMAX_MULTIPLIER;
        unsigned shift = SOFTMAX_SHIFT;
        if (shift)
            index = (index + (UINT64_C(1) << (shift - 1))) >> shift;
        uint32_t weight = index < sizeof(softmax_lut) / sizeof(softmax_lut[0])
                              ? softmax_lut[index] : 0;
        /* Carry the fractional remainder forward to avoid biasing the row sum. */
        uint64_t scaled = (uint64_t)weight * 255 + carry;
        unsigned value = (unsigned)(scaled >> 24);
        carry = scaled & ((UINT64_C(1) << 24) - 1);
        output[i] = (int8_t)((int)value - 128);
        total += value;
    }
    for (int i = TOKENS; i < PADDED_TOKENS; ++i)
        output[i] = INT8_MIN;
    return total;
}

static unsigned test_softmax_edges(void)
{
    int32_t logits[TOKENS];
    int8_t actual[PADDED_TOKENS];
    unsigned mismatches = 0;
    for (int i = 0; i < TOKENS; ++i)
        logits[i] = 0;
    uint32_t total = softmax_row(logits, actual);
    mismatches += total != TOKENS * 255;
    for (int i = 0; i < TOKENS; ++i)
        mismatches += actual[i] != INT8_MAX;
    for (int i = TOKENS; i < PADDED_TOKENS; ++i)
        mismatches += actual[i] != INT8_MIN;
    for (int i = 1; i < TOKENS; ++i)
        logits[i] = -56;
    total = softmax_row(logits, actual);
    uint64_t index = 56 * (uint64_t)SOFTMAX_MULTIPLIER;
    unsigned shift = SOFTMAX_SHIFT;
    if (shift)
        index = (index + (UINT64_C(1) << (shift - 1))) >> shift;
    uint64_t weight = index < sizeof(softmax_lut) / sizeof(softmax_lut[0])
                          ? softmax_lut[index] : 0;
    uint64_t expected_total = ((softmax_lut[0] + (TOKENS - 1) * weight) * 255 +
                               (UINT64_C(1) << 23)) >> 24;
    mismatches += total != expected_total;
    logits[0] = INT32_MAX;
    for (int i = 1; i < TOKENS; ++i)
        logits[i] = INT32_MIN;
    total = softmax_row(logits, actual);
    mismatches += total != 255;
    mismatches += actual[0] != INT8_MAX;
    for (int i = 1; i < PADDED_TOKENS; ++i)
        mismatches += actual[i] != INT8_MIN;
    return mismatches;
}

__attribute__((noinline))
static void run_softmax_value(void)
{
    for (int head = 0; head < HEADS; ++head) {
        int32_t value_sums[HEAD_WIDTH];
        uint32_t probability_totals[TOKENS];
        for (int token = 0; token < TOKENS; ++token)
            probability_totals[token] =
                softmax_row(scores[head][token], probabilities[head][token]);
        for (int lane = 0; lane < HEAD_WIDTH; ++lane) {
            int32_t sum = 0;
            for (int token = 0; token < PADDED_TOKENS; ++token) {
                int8_t value = token < TOKENS
                    ? projections[2][token * FEATURES + head * HEAD_WIDTH + lane]
                    : VALUE_ZERO_POINT;
                packed_values[head][lane][token] = value;
                sum += value;
            }
            value_sums[lane] = sum;
        }
        for (int token = 0; token < TOKENS; ++token) {
            const int8_t *probability = __builtin_assume_aligned(
                probabilities[head][token], 8);
            uint32_t total = probability_totals[token];
            int32_t multiplier = (int32_t)(((UINT64_C(1) << 31) + total / 2) / total);
#if defined(USE_XREQUANT8)
            uint64_t parameters = xrequant8_pack_parameters(multiplier, 31, VALUE_ZERO_POINT);
#endif
            for (int lane = 0; lane < HEAD_WIDTH; ++lane) {
                const int8_t *value = __builtin_assume_aligned(
                    packed_values[head][lane], 8);
                int32_t probability_sum = (int32_t)total - 128 * PADDED_TOKENS;
                int64_t correction = -(int64_t)VALUE_ZERO_POINT * probability_sum
                    + (int64_t)128 * value_sums[lane]
                    - (int64_t)PADDED_TOKENS * 128 * VALUE_ZERO_POINT;
                uint64_t accumulator = (uint64_t)correction;
#if defined(USE_SCALAR_MAC)
                for (int i = 0; i < PADDED_TOKENS; ++i)
                    accumulator += (uint64_t)((int64_t)probability[i] * value[i]);
#else
                for (int i = 0; i < PADDED_TOKENS; i += 8) {
                    uint64_t p, v;
                    __builtin_memcpy(&p, &probability[i], 8);
                    __builtin_memcpy(&v, &value[i], 8);
                    accumulator = xqmac8_execute(accumulator, p, v);
                }
#endif
                int32_t centered = xrequant8_signed_int32((uint32_t)accumulator);
#if defined(USE_XREQUANT8)
                int8_t result = (int8_t)xrequant8_execute(centered, parameters);
#else
                int8_t result = xrequant8_reference(
                    centered, multiplier, 31, VALUE_ZERO_POINT);
#endif
                context[token * FEATURES + head * HEAD_WIDTH + lane] = result;
            }
        }
    }
}

__attribute__((noinline))
static void run_output_projection(void)
{
#if defined(USE_XREQUANT8)
    uint64_t conversion = xrequant8_pack_parameters(
        OUTPUT_CONTEXT_MULTIPLIER, OUTPUT_CONTEXT_SHIFT, OUTPUT_INPUT_ZERO_POINT);
#endif
    for (int i = 0; i < TOKENS * FEATURES; ++i) {
        int32_t centered = (int32_t)context[i] - VALUE_ZERO_POINT;
#if defined(USE_XREQUANT8)
        output_input[i] = (int8_t)xrequant8_execute(centered, conversion);
#else
        output_input[i] = xrequant8_reference(
            centered, OUTPUT_CONTEXT_MULTIPLIER, OUTPUT_CONTEXT_SHIFT,
            OUTPUT_INPUT_ZERO_POINT);
#endif
    }
    uint64_t parameters[FEATURES];
    for (int channel = 0; channel < FEATURES; ++channel)
        parameters[channel] = xrequant8_pack_parameters(
            output_multipliers[channel], output_shifts[channel], OUTPUT_ZERO_POINT);
    run_quantized_projection(output_input, output_weights, output_offsets,
                             output_multipliers, output_shifts, parameters,
                             OUTPUT_ZERO_POINT, attention_output);
}

static int validate_attention(void)
{
    const int8_t *expected[HEADS] = {query_expected, key_expected, value_expected};
    unsigned projection_mismatches = 0, score_mismatches = 0;
    unsigned probability_mismatches = 0, context_mismatches = 0, bad_probability_rows = 0;
    unsigned output_input_mismatches = 0, output_mismatches = 0;
    unsigned edge_mismatches = test_softmax_edges();
    int64_t score_checksum = 0, context_checksum = 0, output_checksum = 0;
    for (int p = 0; p < HEADS; ++p)
        for (int i = 0; i < TOKENS * FEATURES; ++i)
            projection_mismatches += projections[p][i] != expected[p][i];
    for (int head = 0; head < HEADS; ++head)
        for (int token = 0; token < TOKENS; ++token) {
            int8_t maximum_probability = INT8_MIN;
            for (int other = 0; other < TOKENS; ++other) {
                int32_t actual = scores[head][token][other];
                int index = (head * TOKENS + token) * TOKENS + other;
                score_mismatches += actual != attention_expected[index];
                score_checksum += actual;
                int8_t p = probabilities[head][token][other];
                probability_mismatches += p != probability_expected[index];
                if (p > maximum_probability)
                    maximum_probability = p;
            }
            bad_probability_rows += maximum_probability != INT8_MAX;
        }
    for (int i = 0; i < TOKENS * FEATURES; ++i) {
        context_mismatches += context[i] != context_expected[i];
        context_checksum += context[i];
        output_input_mismatches += output_input[i] != output_input_expected[i];
        output_mismatches += attention_output[i] != output_expected[i];
        output_checksum += attention_output[i];
    }
    if (projection_mismatches || score_mismatches || probability_mismatches ||
            context_mismatches || output_input_mismatches || output_mismatches ||
            bad_probability_rows || edge_mismatches) {
        printf("Checkpoint attention failed: projections=%u scores=%u probabilities=%u "
               "context=%u output input=%u output=%u probability rows=%u edge cases=%u\n\r",
               projection_mismatches,
               score_mismatches, probability_mismatches, context_mismatches,
               output_input_mismatches, output_mismatches, bad_probability_rows,
               edge_mismatches);
        return 1;
    }
    printf("Checkpoint attention passed: %d projection outputs, %d scores and probabilities, "
           "%d context and output values; score checksum %lld, context checksum %lld, "
           "output checksum %lld\n\r",
           HEADS * TOKENS * FEATURES, HEADS * TOKENS * TOKENS,
           TOKENS * FEATURES, (long long)score_checksum, (long long)context_checksum,
           (long long)output_checksum);
    return 0;
}

#ifndef CHECKPOINT_ATTENTION_EMBEDDED
int main(void)
{
    run_attention();
    run_softmax_value();
    run_output_projection();
    return validate_attention();
}
#endif
