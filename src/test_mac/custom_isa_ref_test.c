#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#include "custom_isa.h"
#include "custom_isa_ref.h"

static uint32_t random_state = UINT32_C(0x71c3a52d);

static uint32_t next_random(void)
{
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    return random_state;
}

static uint64_t pack_lanes(const int8_t lanes[8])
{
    uint64_t packed = 0;

    for (unsigned lane = 0; lane < 8; lane++) {
        packed |= (uint64_t)(uint8_t)lanes[lane] << (lane * 8U);
    }
    return packed;
}

static int8_t independent_requantize(int32_t accumulator, int32_t multiplier,
                                     uint8_t shift, int8_t zero_point)
{
    int64_t product = (int64_t)accumulator * multiplier;
    int64_t rounded;

    if (shift == 0) {
        rounded = product;
    } else {
        int64_t magnitude = product < 0 ? -product : product;
        int64_t divisor = INT64_C(1) << shift;
        int64_t rounded_magnitude =
            (magnitude + divisor / 2) / divisor;
        rounded = product < 0 ? -rounded_magnitude : rounded_magnitude;
    }

    rounded += zero_point;
    if (rounded < -128) {
        rounded = -128;
    } else if (rounded > 127) {
        rounded = 127;
    }
    return (int8_t)rounded;
}

static int check_requant_case(const char *name, int32_t accumulator,
                              int32_t multiplier, uint8_t shift,
                              int8_t zero_point, int8_t expected)
{
    uint64_t packed =
        xrequant8_pack_parameters(multiplier, shift, zero_point);
    int8_t actual = xrequant8_reference_packed(accumulator, packed);

    if (actual != expected) {
        fprintf(stderr, "%s failed: expected %d, got %d\n",
                name, (int)expected, (int)actual);
        return 1;
    }
    return 0;
}

static int check_case(const char *name, uint64_t accumulator,
                      const int8_t left[8], const int8_t right[8],
                      uint64_t expected)
{
    uint64_t actual = xqmac8_reference(accumulator, pack_lanes(left),
                                       pack_lanes(right));

    if (actual != expected) {
        fprintf(stderr, "%s failed: expected 0x%016" PRIx64
                        ", got 0x%016" PRIx64 "\n",
                name, expected, actual);
        return 1;
    }
    return 0;
}

int main(void)
{
    static const int8_t ones[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    static const int8_t signed_lanes[8] = {-128, 127, -1, 0, 1, -2, 64, -64};
    static const int8_t signed_weights[8] = {1, -1, -128, 127, -1, 2, -2, 2};
    static const int8_t extremes[8] = {-128, -128, -128, -128,
                                       -128, -128, -128, -128};
    int failures = 0;

    failures += check_case("simple sum", 5, ones, ones, 13);
    failures += check_case("signed lanes", 0, signed_lanes, signed_weights,
                          (uint64_t)(int64_t)-388);
    failures += check_case("extreme products", 0, extremes, extremes, 131072);
    failures += check_case("unsigned wraparound", UINT64_MAX, ones, ones, 7);

    failures += check_requant_case("positive half rounds away", 1, 1, 1, 0, 1);
    failures += check_requant_case("negative half rounds away", -1, 1, 1, 0, -1);
    failures += check_requant_case("shift zero", -3, 2, 0, 0, -6);
    failures += check_requant_case("zero point", 3, 1, 1, -1, 1);
    failures += check_requant_case("upper saturation", 100, 2, 0, 0, 127);
    failures += check_requant_case("lower saturation", -100, 2, 0, 0, -128);
    failures += check_requant_case("upper zero-point saturation",
                                   120, 1, 0, 10, 127);
    failures += check_requant_case("lower zero-point saturation",
                                   -120, 1, 0, -10, -128);
    failures += check_requant_case("positive shift boundary",
                                   INT32_MAX, 1, 31, 0, 1);
    failures += check_requant_case("negative shift boundary",
                                   INT32_MIN, 1, 31, 0, -1);

    for (unsigned test = 0; test < 1000; test++) {
        int8_t left[8];
        int8_t right[8];
        int64_t dot_product = 0;
        uint64_t accumulator = ((uint64_t)next_random() << 32) | next_random();

        for (unsigned lane = 0; lane < 8; lane++) {
            uint32_t left_byte = next_random() & 0xffU;
            uint32_t right_byte = next_random() & 0xffU;
            left[lane] = (int8_t)(left_byte < 128U
                                      ? (int32_t)left_byte
                                      : (int32_t)left_byte - 256);
            right[lane] = (int8_t)(right_byte < 128U
                                       ? (int32_t)right_byte
                                       : (int32_t)right_byte - 256);
            dot_product += (int64_t)left[lane] * (int64_t)right[lane];
        }

        failures += check_case("randomized", accumulator, left, right,
                               accumulator + (uint64_t)dot_product);
    }

    for (unsigned test = 0; test < 1000; test++) {
        int32_t accumulator = xrequant8_signed_int32(next_random());
        int32_t multiplier = xrequant8_signed_int32(next_random());
        uint8_t shift = (uint8_t)(next_random() % 32U);
        uint8_t zero_point_byte = (uint8_t)next_random();
        int8_t zero_point = (int8_t)(zero_point_byte < 128U
                                         ? (int32_t)zero_point_byte
                                         : (int32_t)zero_point_byte - 256);
        int8_t expected = independent_requantize(accumulator, multiplier,
                                                 shift, zero_point);
        uint64_t packed =
            xrequant8_pack_parameters(multiplier, shift, zero_point);
        int8_t actual = xrequant8_reference_packed(accumulator, packed);

        if (actual != expected) {
            fprintf(stderr, "Xrequant8 randomized case %u failed: "
                            "expected %d, got %d\n",
                    test, (int)expected, (int)actual);
            failures++;
        }
    }

    if (failures != 0) {
        fprintf(stderr, "Custom ISA reference: %d test(s) failed\n", failures);
        return 1;
    }

    printf("Custom ISA references passed: Xqmac8 4 directed + 1000 randomized; "
           "Xrequant8 10 directed + 1000 randomized\n");
    return 0;
}
