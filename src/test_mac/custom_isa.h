#ifndef CUSTOM_ISA_H
#define CUSTOM_ISA_H

#include <stdint.h>

#define XQMAC8_OPCODE 0x0b
#define XQMAC8_FUNCT3 0
#define XQMAC8_FUNCT7 0
#define XREQUANT8_OPCODE 0x0b
#define XREQUANT8_FUNCT3 0
#define XREQUANT8_FUNCT7 1

#define XQMAC8_STRINGIFY_INNER(value) #value
#define XQMAC8_STRINGIFY(value) XQMAC8_STRINGIFY_INNER(value)

static inline uint64_t xrequant8_pack_parameters(int32_t multiplier,
                                                 uint8_t shift,
                                                 int8_t zero_point)
{
    return (uint64_t)(uint32_t)multiplier |
           ((uint64_t)shift << 32) |
           ((uint64_t)(uint8_t)zero_point << 37);
}

#if defined(__riscv)
static inline uint64_t xqmac8_execute(uint64_t accumulator,
                                      uint64_t packed_left,
                                      uint64_t packed_right)
{
    __asm__ volatile (
        ".insn r " XQMAC8_STRINGIFY(XQMAC8_OPCODE) ", "
        XQMAC8_STRINGIFY(XQMAC8_FUNCT3) ", "
        XQMAC8_STRINGIFY(XQMAC8_FUNCT7) ", %0, %1, %2"
        : "+r"(accumulator)
        : "r"(packed_left), "r"(packed_right));
    return accumulator;
}

static inline int64_t xrequant8_execute(int32_t accumulator,
                                        uint64_t packed_parameters)
{
    int64_t sign_extended_accumulator = accumulator;
    int64_t result;
    __asm__ volatile (
        ".insn r " XQMAC8_STRINGIFY(XREQUANT8_OPCODE) ", "
        XQMAC8_STRINGIFY(XREQUANT8_FUNCT3) ", "
        XQMAC8_STRINGIFY(XREQUANT8_FUNCT7) ", %0, %1, %2"
        : "=r"(result)
        : "r"(sign_extended_accumulator), "r"(packed_parameters));
    return result;
}
#endif

#undef XQMAC8_STRINGIFY
#undef XQMAC8_STRINGIFY_INNER

#endif
