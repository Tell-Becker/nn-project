#ifndef CUSTOM_ISA_REF_H
#define CUSTOM_ISA_REF_H

#include <stdint.h>

static inline int32_t xqmac8_signed_lane(uint64_t packed, unsigned lane)
{
    uint32_t byte = (uint32_t)((packed >> (lane * 8U)) & UINT64_C(0xff));
    return byte < 128U ? (int32_t)byte : (int32_t)byte - 256;
}

static inline uint64_t xqmac8_reference(uint64_t accumulator,
                                       uint64_t packed_left,
                                       uint64_t packed_right)
{
    int64_t dot_product = 0;

    for (unsigned lane = 0; lane < 8; lane++) {
        dot_product += (int64_t)xqmac8_signed_lane(packed_left, lane) *
                       xqmac8_signed_lane(packed_right, lane);
    }

    return accumulator + (uint64_t)dot_product;
}

static inline int32_t xrequant8_signed_int32(uint32_t bits)
{
    int64_t value = bits < UINT32_C(0x80000000)
                        ? (int64_t)bits
                        : (int64_t)bits - INT64_C(0x100000000);
    return (int32_t)value;
}

static inline int8_t xrequant8_signed_int8(uint32_t bits)
{
    int32_t value = bits < UINT32_C(0x80)
                        ? (int32_t)bits
                        : (int32_t)bits - 256;
    return (int8_t)value;
}

static inline int8_t xrequant8_reference(int32_t accumulator,
                                        int32_t multiplier,
                                        uint8_t shift,
                                        int8_t zero_point)
{
    int64_t product = (int64_t)accumulator * (int64_t)multiplier;
    int64_t rounded;

    if (shift == 0) {
        rounded = product;
    } else {
        uint64_t magnitude = product < 0
                                 ? (uint64_t)(-(product + 1)) + 1U
                                 : (uint64_t)product;
        uint64_t rounded_magnitude =
            (magnitude + (UINT64_C(1) << (shift - 1U))) >> shift;
        rounded = product < 0 ? -(int64_t)rounded_magnitude
                              : (int64_t)rounded_magnitude;
    }

    rounded += zero_point;
    if (rounded > 127) {
        return INT8_MAX;
    }
    if (rounded < -128) {
        return INT8_MIN;
    }
    return (int8_t)rounded;
}

static inline int8_t xrequant8_reference_packed(int32_t accumulator,
                                                uint64_t packed_parameters)
{
    int32_t multiplier =
        xrequant8_signed_int32((uint32_t)packed_parameters);
    uint8_t shift = (uint8_t)((packed_parameters >> 32) & UINT64_C(0x1f));
    int8_t zero_point = xrequant8_signed_int8(
        (uint32_t)((packed_parameters >> 37) & UINT64_C(0xff)));

    return xrequant8_reference(accumulator, multiplier, shift, zero_point);
}

#endif
