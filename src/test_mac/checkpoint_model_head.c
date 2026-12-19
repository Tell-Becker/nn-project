#include <stdint.h>

#define TOKENS 1
#define FEATURES 192
#include "quantized_projection_kernel.h"
#include "block_fixedpoint.h"
#include "model_head_fixture.h"

static int8_t normalized[FEATURES] __attribute__((aligned(8)));

void run_model_head(const int8_t *input, int8_t *output)
{
    block_layernorm(input, head_norm_gamma, head_norm_beta, HEAD_EPSILON,
                    HEAD_NORM_ZERO, normalized, TOKENS, FEATURES);
    uint64_t parameters[1000];
    for (int channel = 0; channel < 1000; ++channel)
        parameters[channel] = xrequant8_pack_parameters(
            head_multipliers[channel], head_shifts[channel], HEAD_LOGITS_ZERO);
    run_quantized_linear(normalized, head_weights, head_offsets, head_multipliers,
                         head_shifts, parameters, HEAD_LOGITS_ZERO,
                         FEATURES, 1000, output);
}
