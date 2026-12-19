#ifndef ENCODER_WORKSPACE_H
#define ENCODER_WORKSPACE_H

#include <stdint.h>

#define TOKENS 197
#define FEATURES 192
#define HEADS 3
#define HEAD_WIDTH (FEATURES / HEADS)
#define PADDED_TOKENS (((TOKENS + 7) / 8) * 8)
#define HIDDEN_FEATURES 768

#ifdef DEFINE_ENCODER_WORKSPACE
#define ENCODER_BUFFER(type, name, dimensions) \
    type name dimensions __attribute__((aligned(8)))
#else
#define ENCODER_BUFFER(type, name, dimensions) \
    extern type name dimensions __attribute__((aligned(8)))
#endif

ENCODER_BUFFER(int8_t, encoder_attention_input, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, encoder_block_input, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, projections, [HEADS][TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, packed_keys, [HEADS][TOKENS][HEAD_WIDTH]);
ENCODER_BUFFER(int32_t, key_sums, [HEADS][TOKENS]);
ENCODER_BUFFER(int32_t, scores, [HEADS][TOKENS][TOKENS]);
ENCODER_BUFFER(int8_t, probabilities, [HEADS][TOKENS][PADDED_TOKENS]);
ENCODER_BUFFER(int8_t, packed_values, [HEADS][HEAD_WIDTH][PADDED_TOKENS]);
ENCODER_BUFFER(int8_t, context, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, output_input, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, attention_output, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, residual1, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, norm2, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, mlp1, [TOKENS * HIDDEN_FEATURES]);
ENCODER_BUFFER(int8_t, gelu, [TOKENS * HIDDEN_FEATURES]);
ENCODER_BUFFER(int8_t, mlp2, [TOKENS * FEATURES]);
ENCODER_BUFFER(int8_t, block_output, [TOKENS * FEATURES]);

#undef ENCODER_BUFFER
#endif
