#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#include "custom_isa.h"
#include "custom_isa_ref.h"

#if !defined(__riscv)
#error "This test must be built for RISC-V and run with Spike."
#endif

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

static uint64_t independent_reference(uint64_t accumulator,
                                      const int8_t left[8],
                                      const int8_t right[8])
{
    int64_t dot_product = 0;

    for (unsigned lane = 0; lane < 8; lane++) {
        dot_product += (int64_t)left[lane] * (int64_t)right[lane];
    }
    return accumulator + (uint64_t)dot_product;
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
                              int8_t zero_point)
{
    uint64_t packed =
        xrequant8_pack_parameters(multiplier, shift, zero_point);
    int8_t expected = independent_requantize(accumulator, multiplier,
                                             shift, zero_point);
    int64_t actual = xrequant8_execute(accumulator, packed);
    int64_t expected_sign_extended = expected;

    if (actual != expected_sign_extended) {
        printf("%s failed: expected %lld, got %lld\n\r",
               name, (long long)expected_sign_extended, (long long)actual);
        return 1;
    }
    return 0;
}

static int check_case(const char *name, uint64_t accumulator,
                      const int8_t left[8], const int8_t right[8])
{
    uint64_t packed_left = pack_lanes(left);
    uint64_t packed_right = pack_lanes(right);
    uint64_t expected = independent_reference(accumulator, left, right);
    uint64_t actual = xqmac8_execute(accumulator, packed_left, packed_right);

    if (actual != expected) {
        printf("%s failed: expected 0x%016" PRIx64
               ", got 0x%016" PRIx64 "\n\r",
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

    failures += check_case("simple sum", 5, ones, ones);
    failures += check_case("signed lanes", 0, signed_lanes, signed_weights);
    failures += check_case("extreme products", 0, extremes, extremes);
    failures += check_case("accumulator wraparound", UINT64_MAX, ones, ones);

    for (unsigned test = 0; test < 512; test++) {
        int8_t left[8];
        int8_t right[8];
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
        }
        failures += check_case("randomized", accumulator, left, right);
    }

    failures += check_requant_case("Xrequant8 positive half", 1, 1, 1, 0);
    failures += check_requant_case("Xrequant8 negative half", -1, 1, 1, 0);
    failures += check_requant_case("Xrequant8 shift zero", -3, 2, 0, 0);
    failures += check_requant_case("Xrequant8 zero point", 3, 1, 1, -1);
    failures += check_requant_case("Xrequant8 upper saturation", 100, 2, 0, 0);
    failures += check_requant_case("Xrequant8 lower saturation", -100, 2, 0, 0);
    failures += check_requant_case("Xrequant8 upper zero-point saturation",
                                   120, 1, 0, 10);
    failures += check_requant_case("Xrequant8 lower zero-point saturation",
                                   -120, 1, 0, -10);
    failures += check_requant_case("Xrequant8 positive boundary",
                                   INT32_MAX, 1, 31, 0);
    failures += check_requant_case("Xrequant8 negative boundary",
                                   INT32_MIN, 1, 31, 0);

    for (unsigned test = 0; test < 512; test++) {
        int32_t accumulator = xrequant8_signed_int32(next_random());
        int32_t multiplier = xrequant8_signed_int32(next_random());
        uint8_t shift = (uint8_t)(next_random() % 32U);
        uint8_t zero_point_byte = (uint8_t)next_random();
        int8_t zero_point = (int8_t)(zero_point_byte < 128U
                                         ? (int32_t)zero_point_byte
                                         : (int32_t)zero_point_byte - 256);
        failures += check_requant_case("Xrequant8 randomized",
                                       accumulator, multiplier,
                                       shift, zero_point);
    }

    if (failures != 0) {
        printf("Custom ISA Spike test failed: %d case(s)\n\r", failures);
        return 1;
    }

    printf("Custom ISA Spike tests passed: Xqmac8 4 directed + 512 random; "
           "Xrequant8 10 directed + 512 random\n\r");
    return 0;
}
