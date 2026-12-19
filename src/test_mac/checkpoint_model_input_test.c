#include <stdint.h>
#include <stdio.h>

#include "model_input_fixture.h"

void run_model_input(int8_t *output);
static int8_t output[197 * 192] __attribute__((aligned(8)));

int main(void)
{
    uint64_t start, finish;
    __asm__ volatile ("csrr %0, minstret" : "=r"(start) :: "memory");
    run_model_input(output);
    __asm__ volatile ("csrr %0, minstret" : "=r"(finish) :: "memory");
    unsigned errors = 0;
    int64_t checksum = 0;
    for (int i = 0; i < 197 * 192; ++i) {
        errors += output[i] != embedding_expected[i];
        checksum += output[i];
    }
    if (errors) {
        printf("Model input failed: %u mismatches\n\r", errors);
        return 1;
    }
    printf("Model input passed: checksum %lld, retired instructions %llu\n\r",
           (long long)checksum, (unsigned long long)(finish - start));
    return 0;
}
