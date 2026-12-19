#include <stdint.h>
#include <stdio.h>

#include "custom_isa.h"
#include "custom_isa_ref.h"

#define ENCODER_VALUES (197 * 192)

struct encoder_layer {
    void (*run)(const int8_t *, int8_t *);
    const int8_t *expected;
    int32_t multiplier;
    uint8_t shift;
    int8_t previous_zero;
    int8_t input_zero;
};

#include "encoder_fixture.h"

#if defined(FULL_MODEL)
#include "model_head_fixture.h"
_Static_assert(ENCODER_LAYER_COUNT == 12, "full model requires twelve layers");
void run_model_input(int8_t *output);
void run_model_head(const int8_t *input, int8_t *output);
static int8_t logits[1000] __attribute__((aligned(8)));
#endif

static int8_t input[ENCODER_VALUES] __attribute__((aligned(8)));
static int8_t output[ENCODER_VALUES] __attribute__((aligned(8)));

int main(void)
{
    uint64_t instructions = 0;
#if defined(FULL_MODEL)
    uint64_t start, finish;
    __asm__ volatile ("csrr %0, minstret" : "=r"(start) :: "memory");
    run_model_input(input);
    __asm__ volatile ("csrr %0, minstret" : "=r"(finish) :: "memory");
    instructions += finish - start;
    for (int i = 0; i < ENCODER_VALUES; ++i) {
        if (input[i] != encoder_input[i]) {
            printf("Model embedding failed at %d\n\r", i);
            return 1;
        }
    }
#else
    for (int i = 0; i < ENCODER_VALUES; ++i)
        input[i] = encoder_input[i];
#endif
    for (int layer = 0; layer < ENCODER_LAYER_COUNT; ++layer) {
        const struct encoder_layer *data = &encoder_layers[layer];
        uint64_t start, finish;
        __asm__ volatile ("csrr %0, minstret" : "=r"(start) :: "memory");
        if (layer) {
#if defined(USE_XREQUANT8)
            uint64_t parameters = xrequant8_pack_parameters(
                data->multiplier, data->shift, data->input_zero);
#endif
            for (int i = 0; i < ENCODER_VALUES; ++i) {
                int32_t centered = (int32_t)output[i] - data->previous_zero;
#if defined(USE_XREQUANT8)
                input[i] = (int8_t)xrequant8_execute(centered, parameters);
#else
                input[i] = xrequant8_reference(centered, data->multiplier,
                                                data->shift, data->input_zero);
#endif
            }
        }
        data->run(input, output);
        __asm__ volatile ("csrr %0, minstret" : "=r"(finish) :: "memory");
        instructions += finish - start;
        unsigned errors = 0;
        for (int i = 0; i < ENCODER_VALUES; ++i)
            errors += output[i] != data->expected[i];
        if (errors) {
            printf("Encoder layer %d failed: %u mismatches\n\r", layer, errors);
            return 1;
        }
    }
#if defined(FULL_MODEL)
    __asm__ volatile ("csrr %0, minstret" : "=r"(start) :: "memory");
    run_model_head(output, logits);
    __asm__ volatile ("csrr %0, minstret" : "=r"(finish) :: "memory");
    instructions += finish - start;
    int top1 = 0;
    int64_t checksum = 0;
    for (int i = 0; i < 1000; ++i) {
        if (logits[i] != head_expected[i]) {
            printf("Model classifier failed at %d\n\r", i);
            return 1;
        }
        if (logits[i] > logits[top1])
            top1 = i;
        checksum += logits[i];
    }
    printf("Full model passed: top1 %d, logits checksum %lld, retired instructions %llu\n\r",
           top1, (long long)checksum, (unsigned long long)instructions);
#else
    int64_t checksum = 0;
    for (int i = 0; i < ENCODER_VALUES; ++i)
        checksum += output[i];
    printf("Encoder passed: %d layers, checksum %lld, retired instructions %llu\n\r",
           ENCODER_LAYER_COUNT, (long long)checksum, (unsigned long long)instructions);
#endif
    return 0;
}
