#include <stdint.h>
#include <stdio.h>

#include "custom_isa.h"
#include "custom_isa_ref.h"

#if defined(CHECKPOINT_FIXTURE)
#include "query_fixture.h"
#endif

#define TOKENS 197
#define FEATURES 192
#include "quantized_projection_kernel.h"
#if defined(CHECKPOINT_FIXTURE)
#define OUTPUT_ZERO_POINT FIXTURE_OUTPUT_ZERO_POINT
#else
#define INPUT_ZERO_POINT (-3)
#define OUTPUT_ZERO_POINT 5
#endif

static int8_t activations[TOKENS * FEATURES] __attribute__((aligned(8)));
static int8_t weights[FEATURES * FEATURES] __attribute__((aligned(8)));
static int32_t offsets[FEATURES];
static int32_t multipliers[FEATURES];
static uint8_t shifts[FEATURES];
static uint64_t parameters[FEATURES];
static int8_t output[TOKENS * FEATURES];
#if !defined(CHECKPOINT_FIXTURE)
static uint32_t random_state = UINT32_C(0x6d2b79f5);

static int8_t next_value(void)
{
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    uint32_t byte = random_state & 255U;
    return (int8_t)(byte < 128 ? (int32_t)byte : (int32_t)byte - 256);
}
#endif

static void prepare_data(void)
{
#if defined(CHECKPOINT_FIXTURE)
    __builtin_memcpy(activations, fixture_input, sizeof(activations));
    __builtin_memcpy(weights, fixture_weights, sizeof(weights));
    __builtin_memcpy(offsets, fixture_offsets, sizeof(offsets));
    __builtin_memcpy(multipliers, fixture_multipliers, sizeof(multipliers));
    __builtin_memcpy(shifts, fixture_shifts, sizeof(shifts));
#else
    for (int i = 0; i < TOKENS * FEATURES; ++i)
        activations[i] = next_value();
    for (int channel = 0; channel < FEATURES; ++channel) {
        int32_t sum = 0;
        for (int k = 0; k < FEATURES; ++k) {
            int8_t weight = next_value();
            weights[channel * FEATURES + k] = weight;
            sum += weight;
        }
        int32_t bias = (channel - FEATURES / 2) * 11;
        offsets[channel] = bias - INPUT_ZERO_POINT * sum;
        multipliers[channel] = 1 + channel % 3;
        shifts[channel] = (uint8_t)(9 + channel % 3);
    }
#endif
    for (int channel = 0; channel < FEATURES; ++channel) {
        parameters[channel] = xrequant8_pack_parameters(
            multipliers[channel], shifts[channel], OUTPUT_ZERO_POINT);
    }
}

__attribute__((noinline))
static void quantized_projection(void)
{
    run_quantized_projection(activations, weights, offsets, multipliers, shifts,
                             parameters, OUTPUT_ZERO_POINT, output);
}

#if defined(REPORT_WALLY_CYCLES)
static uint64_t read_cycle(void)
{
    uint64_t cycle;
    __asm__ volatile ("rdcycle %0" : "=r"(cycle) :: "memory");
    return cycle;
}
#endif

int main(void)
{
    prepare_data();
#if defined(REPORT_WALLY_CYCLES)
    uint64_t start = read_cycle();
#endif
    quantized_projection();
#if defined(REPORT_WALLY_CYCLES)
    uint64_t cycles = read_cycle() - start;
#endif
    unsigned mismatches = 0, saturated_low = 0, saturated_high = 0, interior = 0;
    int64_t checksum = 0;
    for (int token = 0; token < TOKENS; ++token) {
        for (int channel = 0; channel < FEATURES; ++channel) {
#if defined(CHECKPOINT_FIXTURE)
            int8_t expected = fixture_expected[token * FEATURES + channel];
#else
            int64_t acc = (channel - FEATURES / 2) * 11;
            for (int k = 0; k < FEATURES; ++k)
                acc += ((int32_t)activations[token * FEATURES + k] -
                        INPUT_ZERO_POINT) * weights[channel * FEATURES + k];
            int8_t expected = xrequant8_reference(
                (int32_t)acc, multipliers[channel], shifts[channel],
                OUTPUT_ZERO_POINT);
#endif
            int8_t actual = output[token * FEATURES + channel];
            mismatches += actual != expected;
            saturated_low += expected == INT8_MIN;
            saturated_high += expected == INT8_MAX;
            interior += expected > INT8_MIN && expected < INT8_MAX;
            checksum += actual;
        }
    }
    if (mismatches
#if !defined(CHECKPOINT_FIXTURE)
        || !saturated_low || !saturated_high || !interior
#endif
    ) {
        printf("Quantized projection failed: mismatches=%u low=%u high=%u interior=%u\n\r",
               mismatches, saturated_low, saturated_high, interior);
        return 1;
    }
#if defined(USE_SCALAR_MAC)
    printf("Configuration: B1 (scalar MAC + scalar requantization)\n\r");
#elif defined(USE_XREQUANT8)
    printf("Configuration: X2 (Xqmac8 + Xrequant8)\n\r");
#else
    printf("Configuration: X1 (Xqmac8 + scalar requantization)\n\r");
#endif
#if defined(REPORT_WALLY_CYCLES)
    printf("Kernel cycles: %llu\n\r", (unsigned long long)cycles);
#endif
#if defined(CHECKPOINT_FIXTURE)
    printf("Checkpoint %s passed: %d x %d by %d x %d; ",
           FIXTURE_PROJECTION_NAME, TOKENS, FEATURES, FEATURES, FEATURES);
#else
    printf("Quantized projection passed: %d x %d by %d x %d; ",
           TOKENS, FEATURES, FEATURES, FEATURES);
#endif
    printf("checksum %lld; low=%u high=%u interior=%u\n\r",
           (long long)checksum,
           saturated_low, saturated_high, interior);
    return 0;
}
