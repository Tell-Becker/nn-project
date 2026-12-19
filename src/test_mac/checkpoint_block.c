#define CHECKPOINT_ATTENTION_EMBEDDED
#include "checkpoint_attention.c"
#include "block_fixture.h"

#define HIDDEN_FEATURES 768
_Static_assert(HIDDEN_FEATURES % 8 == 0, "MLP rows must be 8-byte aligned");

static int8_t residual1[TOKENS * FEATURES] __attribute__((aligned(8)));
static int8_t norm2[TOKENS * FEATURES] __attribute__((aligned(8)));
static int8_t mlp1[TOKENS * HIDDEN_FEATURES] __attribute__((aligned(8)));
static int8_t gelu[TOKENS * HIDDEN_FEATURES] __attribute__((aligned(8)));
static int8_t mlp2[TOKENS * FEATURES];
static int8_t block_output[TOKENS * FEATURES];

#if defined(PROFILE_BLOCK_STAGES)
static uint64_t stage_marks[11];
#define PROFILE_MARK(index) \
    __asm__ volatile ("csrr %0, minstret" : "=r"(stage_marks[index]) :: "memory")
#else
#define PROFILE_MARK(index) ((void)0)
#endif

static uint64_t integer_sqrt(uint64_t value)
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

static int8_t rounded_saturated(int64_t value, int zero)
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

static void layernorm(const int8_t *input, const int32_t *gamma, const int32_t *beta,
                      uint64_t epsilon, int zero, int8_t *output)
{
    for (int token = 0; token < TOKENS; ++token) {
        int32_t sum = 0;
        for (int i = 0; i < FEATURES; ++i)
            sum += input[token * FEATURES + i];
        uint64_t squares = 0;
        for (int i = 0; i < FEATURES; ++i) {
            int64_t centered = (int64_t)input[token * FEATURES + i] * FEATURES - sum;
            squares += (uint64_t)(centered * centered);
        }
        int64_t divisor = (int64_t)integer_sqrt(squares / FEATURES + epsilon);
        for (int i = 0; i < FEATURES; ++i) {
            int64_t centered = (int64_t)input[token * FEATURES + i] * FEATURES - sum;
            int64_t normalized = centered * gamma[i] / divisor + beta[i];
            output[token * FEATURES + i] = rounded_saturated(normalized, zero);
        }
    }
}

static void residual_add(const int8_t *left, const int8_t *right, int left_zero,
                         int right_zero, const int32_t *coeff, int output_zero,
                         int8_t *output)
{
    for (int i = 0; i < TOKENS * FEATURES; ++i) {
        int64_t scaled = (int64_t)(left[i] - left_zero) * coeff[0]
                       + (int64_t)(right[i] - right_zero) * coeff[1];
        output[i] = rounded_saturated(scaled, output_zero);
    }
}

static void mlp_linear(const int8_t *input, const int8_t *weights,
                       const int32_t *offsets, const int32_t *multipliers,
                       const uint8_t *shifts, int zero, int input_features,
                       int output_features, int8_t *output)
{
    uint64_t parameters[HIDDEN_FEATURES];
    for (int channel = 0; channel < output_features; ++channel)
        parameters[channel] = xrequant8_pack_parameters(
            multipliers[channel], shifts[channel], zero);
    run_quantized_linear(input, weights, offsets, multipliers, shifts, parameters,
                         zero, input_features, output_features, output);
}

__attribute__((noinline))
static void run_block(void)
{
    PROFILE_MARK(0);
    layernorm(block_input, norm1_gamma, norm1_beta, NORM1_EPS, NORM1_ZERO,
              attention_input);
    PROFILE_MARK(1);
    run_attention();
    PROFILE_MARK(2);
    run_softmax_value();
    PROFILE_MARK(3);
    run_output_projection();
    PROFILE_MARK(4);
    residual_add(block_input, attention_output, BLOCK_INPUT_ZERO, OUTPUT_ZERO_POINT,
                 residual1_coeff, RESIDUAL1_ZERO, residual1);
    PROFILE_MARK(5);
    layernorm(residual1, norm2_gamma, norm2_beta, NORM2_EPS, NORM2_ZERO, norm2);
    PROFILE_MARK(6);
    mlp_linear(norm2, mlp1_weights, mlp1_offsets, mlp1_multipliers, mlp1_shifts,
               MLP1_ZERO, FEATURES, HIDDEN_FEATURES, mlp1);
    PROFILE_MARK(7);
    for (int i = 0; i < TOKENS * HIDDEN_FEATURES; ++i)
        gelu[i] = gelu_lut[(int)mlp1[i] + 128];
    PROFILE_MARK(8);
    mlp_linear(gelu, mlp2_weights, mlp2_offsets, mlp2_multipliers, mlp2_shifts,
               MLP2_ZERO, HIDDEN_FEATURES, FEATURES, mlp2);
    PROFILE_MARK(9);
    residual_add(residual1, mlp2, RESIDUAL1_ZERO, MLP2_ZERO, residual2_coeff,
                 BLOCK_OUTPUT_ZERO, block_output);
    PROFILE_MARK(10);
}

static unsigned mismatches(const int8_t *actual, const int8_t *expected, int count)
{
    unsigned errors = 0;
    for (int i = 0; i < count; ++i)
        errors += actual[i] != expected[i];
    return errors;
}

int main(void)
{
    uint64_t start, finish;
    __asm__ volatile ("csrr %0, minstret" : "=r"(start) :: "memory");
    run_block();
    __asm__ volatile ("csrr %0, minstret" : "=r"(finish) :: "memory");
    int attention_error = validate_attention();
    unsigned n1 = mismatches(attention_input, norm1_expected, TOKENS * FEATURES);
    unsigned r1 = mismatches(residual1, residual1_expected, TOKENS * FEATURES);
    unsigned n2 = mismatches(norm2, norm2_expected, TOKENS * FEATURES);
    unsigned m1 = mismatches(mlp1, mlp1_expected, TOKENS * HIDDEN_FEATURES);
    unsigned g = mismatches(gelu, gelu_expected, TOKENS * HIDDEN_FEATURES);
    unsigned m2 = mismatches(mlp2, mlp2_expected, TOKENS * FEATURES);
    unsigned result = mismatches(block_output, block_expected, TOKENS * FEATURES);
    int64_t checksum = 0;
    for (int i = 0; i < TOKENS * FEATURES; ++i)
        checksum += block_output[i];
    if (attention_error || n1 || r1 || n2 || m1 || g || m2 || result) {
        printf("Block failed: norm1=%u residual1=%u norm2=%u mlp1=%u "
               "gelu=%u mlp2=%u output=%u\n\r", n1, r1, n2, m1, g, m2, result);
        return 1;
    }
    printf("Block passed: %d outputs, checksum %lld, retired instructions %llu\n\r",
           TOKENS * FEATURES, (long long)checksum, (unsigned long long)(finish - start));
#if defined(PROFILE_BLOCK_STAGES)
    static const char *const names[] = {
        "norm1", "qkv_scores", "softmax_value", "attention_output", "residual1",
        "norm2", "mlp1", "gelu", "mlp2", "residual2"
    };
    for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); ++i)
        printf("Block stage %s: %llu\n\r", names[i],
               (unsigned long long)(stage_marks[i + 1] - stage_marks[i]));
#endif
    return 0;
}
