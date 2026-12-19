#include <stdint.h>

#define TOKENS 197
#define FEATURES 192
#include "quantized_projection_kernel.h"
#include "block_fixedpoint.h"
#include "model_input_fixture.h"

static int8_t patch_output[TOKENS * FEATURES] __attribute__((aligned(8)));

void run_model_input(int8_t *output)
{
    uint64_t parameters[FEATURES];
    for (int channel = 0; channel < FEATURES; ++channel)
        parameters[channel] = xrequant8_pack_parameters(
            patch_multipliers[channel], patch_shifts[channel], PATCH_ZERO);
    run_quantized_linear(pixel_patches, patch_weights, patch_offsets,
                         patch_multipliers, patch_shifts, parameters,
                         PATCH_ZERO, 768, FEATURES, patch_output);
    for (int i = 0; i < FEATURES; ++i)
        patch_output[i] = PATCH_ZERO;
    for (int i = 0; i < TOKENS * FEATURES; ++i) {
        int64_t scaled = (int64_t)(patch_output[i] - PATCH_ZERO) * embedding_coefficients[0]
                       + (int64_t)(position_values[i] - POSITION_ZERO) * embedding_coefficients[1];
        output[i] = rounded_saturated(scaled, EMBEDDING_ZERO);
    }
}
