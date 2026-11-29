import unittest

import numpy as np

from deit_tiny_quantization import (
    fixed_point_multiplier,
    fixed_point_requantize,
    linear_int32_reference,
    quantize_asymmetric_int8,
    quantize_asymmetric_int8_with_params,
    quantize_symmetric_weights_per_channel,
    quantized_linear_to_float,
)


class QuantizationTests(unittest.TestCase):
    def test_fixed_point_requantization_rounding_and_saturation(self):
        scale = 0.25
        multiplier, shift = fixed_point_multiplier(scale)

        self.assertGreaterEqual(multiplier, 1)
        self.assertLessEqual(shift, 31)
        self.assertEqual(fixed_point_requantize(10, scale, 0), 3)
        self.assertEqual(fixed_point_requantize(-10, scale, 0), -3)
        self.assertEqual(fixed_point_requantize(1000, scale, 127), 127)
        self.assertEqual(fixed_point_requantize(-1000, scale, -128), -128)

    def test_asymmetric_activation_quantization_includes_zero(self):
        values = np.array([-2.0, -1.0, 0.0, 1.0, 3.0], dtype=np.float32)
        quantized, scale, zero_point = quantize_asymmetric_int8(values)

        self.assertEqual(quantized.dtype, np.int8)
        self.assertEqual(int(quantized[2]), int(zero_point))
        self.assertEqual(int(quantized.min()), -128)
        self.assertEqual(int(quantized.max()), 127)
        np.testing.assert_allclose(
            (quantized.astype(np.float32) - zero_point) * scale,
            values,
            atol=float(scale),
        )

    def test_constant_zero_activation_has_valid_scale(self):
        quantized, scale, zero_point = quantize_asymmetric_int8(
            np.zeros((2, 3), dtype=np.float32)
        )

        self.assertTrue(np.isfinite(scale))
        self.assertGreater(float(scale), 0.0)
        self.assertEqual(int(zero_point), 0)
        np.testing.assert_array_equal(
            quantized, np.zeros((2, 3), dtype=np.int8)
        )

    def test_activation_fixture_uses_shared_calibration_parameters(self):
        test_input = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        quantized = quantize_asymmetric_int8_with_params(test_input, 0.1, -3)

        np.testing.assert_array_equal(
            quantized, np.array([-13, -3, 7], dtype=np.int8)
        )

    def test_per_channel_weights_and_zero_channel(self):
        weights = np.array(
            [[0.0, 1.0, -2.0], [0.0, 0.0, 0.0]], dtype=np.float32
        )
        quantized, scales = quantize_symmetric_weights_per_channel(weights)

        self.assertEqual(quantized.dtype, np.int8)
        self.assertEqual(int(quantized[0, 2]), -127)
        self.assertEqual(float(scales[1]), 1.0)
        np.testing.assert_array_equal(quantized[1], np.zeros(3, dtype=np.int8))

    def test_linear_reference_applies_activation_zero_point(self):
        activations = np.array([[11, 13], [12, 9]], dtype=np.int8)
        weights = np.array([[2, -3], [-1, 4]], dtype=np.int8)
        bias = np.array([5, -2], dtype=np.int32)

        actual = linear_int32_reference(activations, weights, bias, 10)
        expected = np.array([[-2, 9], [12, -8]], dtype=np.int32)
        np.testing.assert_array_equal(actual, expected)

    def test_linear_reference_rejects_int32_accumulator_overflow(self):
        with self.assertRaises(OverflowError):
            linear_int32_reference(
                np.array([[1]], dtype=np.int8),
                np.array([[1]], dtype=np.int8),
                np.array([np.iinfo(np.int32).max], dtype=np.int32),
                0,
            )

    def test_dequantization_uses_per_output_scales(self):
        accumulators = np.array([[2, -3]], dtype=np.int32)
        actual = quantized_linear_to_float(
            accumulators,
            np.float32(0.5),
            np.array([0.25, 0.125], dtype=np.float32),
        )
        np.testing.assert_allclose(
            actual, np.array([[0.25, -0.1875]], dtype=np.float32)
        )

    def test_rejects_non_finite_values(self):
        with self.assertRaises(ValueError):
            quantize_asymmetric_int8(np.array([np.nan], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
