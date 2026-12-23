import unittest
from contextlib import nullcontext
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from analyze_encoder_drift import dequantize_boundary, run_suffix, validate_embedding
from block_integer import (
    gelu_table, integer_layernorm, layernorm_parameters, linear_fixture, residual_add,
)
from export_deit_tiny_w8a8 import (
    capture_projection_inputs, image_source, load_evaluation_images, select_encoder_layer,
)
from prepare_attention_baremetal import (
    attention_context, attention_scores, integer_softmax, load_fixtures,
    load_output_fixture, requantize_context,
)
from prepare_block_baremetal import load_chained_input
from prepare_encoder_baremetal import load_chain
from prepare_model_input import image_to_patches
from prepare_model_head import (
    classifier_preclamp, intermediate_logit_diagnostics, logit_diagnostics,
)
from deit_tiny_quantization import (
    fixed_point_multiplier,
    fixed_point_requantize,
    linear_int32_reference,
    quantize_asymmetric_int8,
    quantize_asymmetric_int8_with_params,
    quantize_symmetric_weights_per_channel,
    quantized_linear_to_float,
)
from prepare_query_projection_baremetal import build_fixture
from run_full_model_evaluation import (
    compare_calibration, evaluation_cases, labeled_statistics, load_labeled_manifest,
    parse_model_result,
)
from run_full_model_evaluation import main as run_evaluation


class QuantizationTests(unittest.TestCase):
    def test_labeled_evaluation_manifest_and_statistics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "example.png"
            image.write_bytes(b"fixture")
            manifest = root / "labels.json"
            manifest.write_text(json.dumps([{"image": "example.png", "label": 12}]))
            images, labels = load_labeled_manifest(manifest)
            self.assertEqual(images, [str(image)])
            self.assertEqual(labels, [12])
            statistics = labeled_statistics([{"integer_top1": 12, "float_top1": 2}], labels)
            self.assertEqual(statistics["integer_top1_accuracy"], 1.0)
            self.assertEqual(statistics["float_top1_accuracy"], 0.0)
            manifest.write_text(json.dumps([{"image": "example.png", "label": True}]))
            with self.assertRaisesRegex(ValueError, "class index"):
                load_labeled_manifest(manifest)
            manifest.write_text(json.dumps([{"image": "missing.png", "label": 12}]))
            with self.assertRaisesRegex(ValueError, "not found"):
                load_labeled_manifest(manifest)
            with self.assertRaisesRegex(ValueError, "same nonzero length"):
                labeled_statistics([], [])

    def test_labeled_batch_records_ground_truth_and_separate_accuracy(self):
        from PIL import Image

        with TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "example.png"
            Image.new("RGB", (4, 4), (30, 50, 70)).save(image)
            manifest = root / "labels.json"
            manifest.write_text(json.dumps([{"image": "example.png", "label": 12}]))
            samples, _, index = load_evaluation_images([], 2, 100, evaluation_image=str(image))
            head = {"integer_top1": 12, "float_top1": 2, "checksum": -7,
                    "mean_absolute_logit_error": 0.1, "max_absolute_logit_error": 0.2,
                    "evaluation_source": image_source(samples[index]),
                    "evaluation": "separate evaluation image"}

            def fake_run(command, log_path):
                if "scripts/run_full_model_bringup.py" in command:
                    model = Path(command[command.index("--output-dir") + 1])
                    model.mkdir()
                    (model / "model_head_summary.json").write_text(json.dumps(head))
                    log_path.write_text("Full model passed: top1 12, logits checksum -7, "
                                        "retired instructions 123\n")

            output = root / "output"
            arguments = ["evaluation", "--output-dir", str(output), "--seed", "100",
                         "--evaluation-manifest", str(manifest)]
            with patch("sys.argv", arguments), patch(
                    "run_full_model_evaluation.run_logged", side_effect=fake_run):
                with redirect_stdout(StringIO()):
                    run_evaluation()
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["cases"][0]["ground_truth_class"], 12)
            self.assertEqual(summary["labeled_evaluation"]["integer_correct"], 1)
            self.assertEqual(summary["labeled_evaluation"]["float_correct"], 0)

    def test_encoder_drift_dequantization_and_embedding_guard(self):
        values = np.full((197, 192), 3, dtype=np.int8)
        np.testing.assert_array_equal(dequantize_boundary(values, 0.5, 1),
                                      np.ones((197, 192), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "quantization"):
            dequantize_boundary(values, 0.0, 0)
        metadata = {"checkpoint": "m", "checkpoint_revision": "r", "sources": [],
                    "preprocessing": {}, "evaluation_source": None, "layer_index": -1}
        embedding = {"output": values, "output_scale": 0.5, "output_zero_point": 1,
                     "metadata_json": json.dumps(metadata)}
        block = {"input": values.copy(), "input_scale": 0.5, "input_zero_point": 1,
                 "metadata_json": json.dumps({**metadata, "layer_index": 0})}
        validate_embedding(embedding, block)
        block["input"][0, 0] = 4
        with self.assertRaisesRegex(ValueError, "differs"):
            validate_embedding(embedding, block)

    def test_float_suffix_starts_after_chosen_boundary(self):
        layers = [lambda x: (x + 1,), lambda x: x * 2]
        base = SimpleNamespace(encoder=SimpleNamespace(layer=layers), layernorm=lambda x: x)
        model = SimpleNamespace(base_model=base, classifier=lambda x: x + 3)
        hidden = np.array([[[1.0]]])
        np.testing.assert_array_equal(run_suffix(model, hidden, 0), [[7.0]])
        np.testing.assert_array_equal(run_suffix(model, hidden, 1), [[5.0]])
        np.testing.assert_array_equal(run_suffix(model, hidden, 2), [[4.0]])

    def test_logit_diagnostics_reports_prediction_reversal_and_ties(self):
        integers = np.array([4, 5, 5, -128], dtype=np.int8)
        floats = np.array([1.2, 1.1, 0.9, -5.0], dtype=np.float32)
        result = logit_diagnostics(integers, floats, 0.25, 0, [4, 5, 5, -130])
        self.assertEqual(result["integer_top1_tie_count"], 2)
        self.assertEqual(result["integer_top1_margin"], 0)
        self.assertAlmostEqual(result["float_top1_margin"], 0.1, places=6)
        self.assertEqual(result["integer_logit_at_integer_top1"], 1.25)
        self.assertEqual(result["integer_logit_at_float_top1"], 1.0)
        self.assertEqual(result["int8_lower_boundary_count"], 1)
        self.assertEqual(result["clipped_below_int8"], 1)

    def test_intermediate_logits_measure_disagreement_and_error(self):
        result = intermediate_logit_diagnostics([0.3, 0.9], [0.8, 0.7])
        self.assertEqual(result["top1"], 1)
        self.assertAlmostEqual(result["mean_absolute_logit_error"], 0.35)
        self.assertAlmostEqual(result["max_absolute_logit_error"], 0.5)
        with self.assertRaisesRegex(ValueError, "matching"):
            intermediate_logit_diagnostics([1.0], [1.0, 2.0])

    def test_classifier_preclamp_identifies_actual_saturation(self):
        inputs = np.array([[127, 127]], dtype=np.int8)
        fixture = linear_fixture(inputs, np.eye(2, dtype=np.float32), np.zeros(2),
                                 1.0, 0, 0.25, 0)
        raw = classifier_preclamp(inputs, fixture, 0)
        self.assertTrue(np.all(raw > 127))
        np.testing.assert_array_equal(fixture["expected"], [[127, 127]])
        fixture["expected"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "differs"):
            classifier_preclamp(inputs, fixture, 0)

    def test_logit_diagnostics_rejects_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "matching"):
            logit_diagnostics(np.array([1, 2]), [1.0, 2.0], 0.1, 0, [1, 2])
        with self.assertRaisesRegex(ValueError, "finite"):
            logit_diagnostics(np.array([1, 2], dtype=np.int8), [1.0, np.nan], 0.1, 0, [1, 2])
        with self.assertRaisesRegex(ValueError, "zero point"):
            logit_diagnostics(np.array([1, 2], dtype=np.int8), [1.0, 2.0], 0.1, 128, [1, 2])
        with self.assertRaisesRegex(ValueError, "do not match"):
            logit_diagnostics(np.array([1, 2], dtype=np.int8), [1.0, 2.0], 0.1, 0, [1, 3])

    def test_batch_evaluation_rejects_duplicate_images(self):
        sources, cases = evaluation_cases([], 2, 100, [], [102, 103])
        self.assertEqual(len(sources), 2)
        self.assertEqual(len(cases), 2)
        with self.assertRaisesRegex(ValueError, "duplicate decoded"):
            evaluation_cases([], 2, 100, [], [102, 102])
        with self.assertRaisesRegex(ValueError, "duplicates a calibration"):
            evaluation_cases([], 2, 100, [], [101])
        with TemporaryDirectory() as directory:
            images, _, _ = load_evaluation_images([], 1, 200, evaluation_seed=201)
            first = Path(directory) / "first.png"
            second = Path(directory) / "second.png"
            images[1]["image"].save(first)
            images[1]["image"].save(second)
            with self.assertRaisesRegex(ValueError, "duplicate decoded"):
                evaluation_cases([], 1, 200, [str(first), str(second)], [])

    def test_batch_result_requires_matching_successful_model(self):
        head = {"integer_top1": 9, "float_top1": 8, "checksum": -7,
                "mean_absolute_logit_error": 0.1, "max_absolute_logit_error": 0.2}
        log = "Full model passed: top1 9, logits checksum -7, retired instructions 123\n"
        self.assertEqual(parse_model_result(log, head)["retired_instructions"], 123)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            parse_model_result(log + log, head)
        with self.assertRaisesRegex(ValueError, "does not match"):
            parse_model_result(log.replace("checksum -7", "checksum 7"), head)
        with self.assertRaisesRegex(ValueError, "invalid classifier error"):
            parse_model_result(log, {**head, "mean_absolute_logit_error": float("nan")})
        diagnostic = {"top1": 8, "mean_absolute_logit_error": 0.1}
        result = parse_model_result(log, {**head, "float_head_on_integer_encoder": diagnostic})
        self.assertEqual(result["float_head_on_integer_encoder"], diagnostic)

    def test_batch_calibration_rejects_changed_calibration_not_evaluation(self):
        from run_full_model_evaluation import BLOCK_CALIBRATION

        with TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.npz"
            candidate = Path(directory) / "candidate.npz"
            values = {key: np.array([1, 2, 3]) for key in BLOCK_CALIBRATION}
            np.savez(reference, **values)
            changed = {key: value.copy() for key, value in values.items()}
            changed["norm1"][2] = 9
            np.savez(candidate, **changed)
            compare_calibration(reference, candidate, 2, True)
            changed["norm1"][0] = 9
            np.savez(candidate, **changed)
            with self.assertRaisesRegex(ValueError, "calibration differs"):
                compare_calibration(reference, candidate, 2, True)

    def test_evaluation_images_are_separate_from_calibration(self):
        images, count, evaluation = load_evaluation_images([], 2, 100, evaluation_seed=102)
        self.assertEqual((len(images), count, evaluation), (3, 2, 2))
        with self.assertRaisesRegex(ValueError, "duplicates"):
            load_evaluation_images([], 2, 100, evaluation_seed=101)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "same.png"
            images[0]["image"].save(path)
            with self.assertRaisesRegex(ValueError, "duplicates"):
                load_evaluation_images([path], 1, 100, evaluation_seed=100)

    def test_projection_output_scale_excludes_evaluation_capture(self):
        shape = (197, 192)
        values = np.zeros(shape, dtype=np.int8)
        reference = np.full(shape, 100, dtype=np.float32)
        calibration = np.ones((1, *shape), dtype=np.float32)
        arrays = {
            "input_q": values, "weight_q": np.zeros((192, 192), dtype=np.int8),
            "bias_q": np.zeros(192, dtype=np.int32),
            "accumulators": np.zeros(shape, dtype=np.int32),
            "weight_scales": np.ones(192, dtype=np.float32),
            "input_scale": np.asarray(1.0, dtype=np.float32),
            "input_zero_point": np.asarray(0, dtype=np.int32),
            "output_float_reference": reference, "output_calibration": calibration,
        }
        fixture = build_fixture(arrays)
        _, expected_scale, _ = quantize_asymmetric_int8(calibration)
        self.assertEqual(fixture["summary"]["output_scale"], float(expected_scale))
        arrays["output_float_reference"] *= 2
        self.assertEqual(build_fixture(arrays)["summary"]["output_scale"], float(expected_scale))
        arrays["metadata_json"] = np.asarray(json.dumps({
            "evaluation_source": {"source": "held-out"},
            "activation_calibration": {"sources": ["calibration"]},
        }))
        del arrays["output_calibration"]
        with self.assertRaisesRegex(ValueError, "separate output calibration"):
            build_fixture(arrays)
        arrays["output_calibration"] = np.concatenate((calibration, calibration))
        with self.assertRaisesRegex(ValueError, "capture count"):
            build_fixture(arrays)

    def test_integer_layernorm_including_constant_row(self):
        x = np.array([[-7, -1, 2, 6], [4, 4, 4, 4]], dtype=np.int8)
        gamma = np.ones(4, dtype=np.float32)
        beta = np.zeros(4, dtype=np.float32)
        g, b, eps = layernorm_parameters(gamma, beta, 0.1, 0.02, 1e-12, 4)
        actual = integer_layernorm(x, g, b, eps, -3)
        float_x = x.astype(np.float64) * 0.1
        expected = (float_x - float_x.mean(axis=1, keepdims=True)) / np.sqrt(
            float_x.var(axis=1, keepdims=True) + 1e-12
        )
        np.testing.assert_allclose((actual.astype(np.int32) + 3) * 0.02, expected, atol=0.1)
        np.testing.assert_array_equal(actual[1], np.full(4, -3))

    def test_residual_scaling_and_gelu_zero(self):
        left = np.array([[-10, 20]], dtype=np.int8)
        right = np.array([[10, -20]], dtype=np.int8)
        actual, _ = residual_add(left, right, 0.25, 0, 0.125, 0, 0.125, 0)
        np.testing.assert_array_equal(actual, left)
        table = gelu_table(0.1, 0, 0.1, -3)
        self.assertEqual(int(table[128]), -3)
        self.assertGreater(int(table[138]), int(table[118]))

    def test_integer_linear_supports_non_square_weights(self):
        x = np.array([[2, -3], [0, 1]], dtype=np.int8)
        weights = np.array([[1.0, 0.0], [0.0, -1.0], [0.0, 0.0]], dtype=np.float32)
        fixture = linear_fixture(x, weights, np.zeros(3), 0.25, 0, 0.25, 0)
        np.testing.assert_array_equal(fixture["expected"],
                                      np.array([[2, 3, 0], [0, -1, 0]], dtype=np.int8))

    def test_context_requantization_rounds_and_saturates(self):
        context = np.array([[-128, -5, -1, 0, 1, 5, 127]], dtype=np.int8)
        for source_scale in (0.5, 2.5):
            actual, _, _ = requantize_context(context, source_scale, 0, 1.0, -3)
            expected = np.array([[
                fixed_point_requantize(int(value), source_scale, -3)
                for value in context[0]
            ]], dtype=np.int8)
            np.testing.assert_array_equal(actual, expected)

    def test_output_fixture_requires_same_checkpoint_and_operator(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "output.npz"
            metadata = {
                "checkpoint": "model", "checkpoint_revision": "revision",
                "activation_calibration": {"sources": ["image"]},
                "preprocessing": {"size": 224},
                "operator": "deit.encoder.layer.0.attention.output.dense",
            }
            np.savez(path, metadata_json=np.asarray(json.dumps(metadata)))
            identity = ("model", "revision", ["image"], {"size": 224}, 0.1, 0)
            with patch("prepare_attention_baremetal.build_fixture"):
                load_output_fixture(path, identity)
                with self.assertRaisesRegex(ValueError, "preprocessing"):
                    load_output_fixture(
                        path, ("model", "revision", ["image"], {"size": 112}, 0.1, 0)
                    )
                metadata["operator"] = "deit.encoder.layer.0.attention.attention.query"
                np.savez(path, metadata_json=np.asarray(json.dumps(metadata)))
                with self.assertRaisesRegex(ValueError, "expected attention output"):
                    load_output_fixture(path, identity)

    def test_integer_softmax_preserves_ties_and_extreme_scores(self):
        scores = np.zeros((1, 2, 197), dtype=np.int32)
        scores[0, 1, :] = np.iinfo(np.int32).min
        scores[0, 1, 0] = np.iinfo(np.int32).max
        probabilities, _, _, _ = integer_softmax(scores, 0.1, 64)
        unsigned = probabilities.astype(np.int32) + 128
        np.testing.assert_array_equal(unsigned.sum(axis=-1), [[197 * 255, 255]])
        self.assertTrue(np.all(unsigned[0, 0] == 255))
        self.assertEqual(int(unsigned[0, 1, 0]), 255)
        self.assertTrue(np.all(unsigned[0, 1, 1:] == 0))

        values = np.tile(np.array([[127, -128, 5]], dtype=np.int8), (197, 1))
        context = attention_context(probabilities, values, 5)
        np.testing.assert_array_equal(context, np.tile(values[0], (2, 1)))

    def test_attention_context_rejects_invalid_relative_weights(self):
        with self.assertRaisesRegex(ValueError, "maximum weight"):
            attention_context(
                np.zeros((1, 1, 2), dtype=np.int8),
                np.zeros((2, 1), dtype=np.int8), 0,
            )

    def test_softmax_carries_fractional_weights_and_normalizes_each_row(self):
        scores = np.full((1, 1, 197), -56, dtype=np.int32)
        scores[0, 0, 0] = 0
        probabilities, lut, multiplier, shift = integer_softmax(scores, 0.1, 64)
        index = (56 * multiplier + (1 << (shift - 1))) >> shift
        expected_sum = ((int(lut[0]) + 196 * int(lut[index])) * 255 +
                        (1 << 23)) >> 24
        self.assertEqual(int((probabilities.astype(np.int32) + 128).sum()), expected_sum)
        relative = probabilities.astype(np.float64) + 128
        actual = relative / relative.sum(axis=-1, keepdims=True)
        exact = np.exp(scores.astype(np.float64) * (0.1 / 8))
        exact /= exact.sum(axis=-1, keepdims=True)
        self.assertLess(float(np.max(np.abs(actual - exact))), 0.0001)

        scores[0, 0, 1:] = -500
        probabilities, _, _, _ = integer_softmax(scores, 0.1, 64)
        relative = probabilities.astype(np.float64) + 128
        actual = relative / relative.sum(axis=-1, keepdims=True)
        exact = np.exp(scores.astype(np.float64) * (0.1 / 8))
        exact /= exact.sum(axis=-1, keepdims=True)
        self.assertLess(float(np.max(np.abs(actual - exact))), 0.003)

        weights = np.array([[[127, -128], [0, 127]]], dtype=np.int8)
        values = np.array([[-128], [127]], dtype=np.int8)
        np.testing.assert_array_equal(
            attention_context(weights, values, 0),
            np.array([[-128], [42]], dtype=np.int8),
        )

    def test_attention_scores_correct_zero_points_and_head_layout(self):
        query = np.array([[1, 2, -4, 3], [3, -1, 2, 5]], dtype=np.int8)
        key = np.array([[4, -2, 6, 1], [-3, 5, 0, -2]], dtype=np.int8)
        actual = attention_scores(query, key, 1, -2, heads=2)
        expected = np.empty((2, 2, 2), dtype=np.int32)
        for head in range(2):
            for i in range(2):
                for j in range(2):
                    expected[head, i, j] = sum(
                        (int(query[i, head * 2 + k]) - 1) *
                        (int(key[j, head * 2 + k]) + 2)
                        for k in range(2)
                    )
        np.testing.assert_array_equal(actual, expected)
        with self.assertRaisesRegex(ValueError, "divisible"):
            attention_scores(query, key, 1, -2, heads=3)

    def test_attention_fixtures_reject_different_inputs_or_operators(self):
        prefix = "deit.encoder.layer.0.attention.attention."
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{name}.npz" for name in ("query", "key", "value")]
            for name, path in zip(("query", "key", "value"), paths):
                metadata = {
                    "checkpoint": "fixture",
                    "checkpoint_revision": "revision",
                    "activation_calibration": {"sources": ["image"]},
                    "preprocessing": {"size": 224},
                    "operator": prefix + name,
                }
                np.savez(path, metadata_json=np.asarray(json.dumps(metadata)),
                         input_scale=np.asarray(0.1), input_zero_point=np.asarray(-3))
            fixtures = [{"input": np.array([1], dtype=np.int8)} for _ in paths]
            with patch("prepare_attention_baremetal.build_fixture", side_effect=fixtures):
                loaded, _ = load_fixtures(paths)
                self.assertEqual(len(loaded), 3)
            fixtures[1] = {"input": np.array([2], dtype=np.int8)}
            with patch("prepare_attention_baremetal.build_fixture", side_effect=fixtures):
                with self.assertRaisesRegex(ValueError, "input differs"):
                    load_fixtures(paths)
            with patch("prepare_attention_baremetal.build_fixture", side_effect=fixtures):
                with self.assertRaisesRegex(ValueError, "expected operator"):
                    load_fixtures((paths[1], paths[0], paths[2]))

    def test_capture_selects_key_and_removes_hooks(self):
        data = np.arange(6, dtype=np.float32).reshape(1, 2, 3)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = data
        projection = Mock()
        input_hook = Mock()
        output_hook = Mock()
        projection.register_forward_pre_hook.return_value = input_hook
        projection.register_forward_hook.return_value = output_hook
        attention = SimpleNamespace(query=Mock(), key=projection, value=Mock())
        layer = SimpleNamespace(attention=SimpleNamespace(attention=attention))
        model = Mock()
        model.base_model.encoder.layer = [layer]

        def run_model(**_kwargs):
            projection.register_forward_pre_hook.call_args.args[0](projection, (tensor,))
            projection.register_forward_hook.call_args.args[0](projection, (), tensor)

        model.side_effect = run_model
        processor = Mock(return_value={})
        torch = SimpleNamespace(inference_mode=nullcontext)
        selected, inputs, outputs = capture_projection_inputs(
            model, processor, [{"image": object()}], torch, "key"
        )
        self.assertIs(selected, projection)
        np.testing.assert_array_equal(inputs[0], data)
        np.testing.assert_array_equal(outputs[0], data)
        input_hook.remove.assert_called_once()
        output_hook.remove.assert_called_once()
        attention.query.register_forward_pre_hook.assert_not_called()
        attention.value.register_forward_pre_hook.assert_not_called()

    def test_capture_selects_attention_output(self):
        data = np.zeros((1, 2, 3), dtype=np.float32)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = data
        projection = Mock()
        attention = SimpleNamespace(attention=Mock(), output=SimpleNamespace(dense=projection))
        layer = SimpleNamespace(attention=attention)
        model = Mock()
        model.base_model.encoder.layer = [layer]

        def run_model(**_kwargs):
            projection.register_forward_pre_hook.call_args.args[0](projection, (tensor,))
            projection.register_forward_hook.call_args.args[0](projection, (), tensor)

        model.side_effect = run_model
        selected, inputs, outputs = capture_projection_inputs(
            model, Mock(return_value={}), [{"image": object()}],
            SimpleNamespace(inference_mode=nullcontext), "attention_output",
        )
        self.assertIs(selected, projection)
        np.testing.assert_array_equal(inputs[0], data)
        np.testing.assert_array_equal(outputs[0], data)
        attention.attention.query.register_forward_pre_hook.assert_not_called()

    def test_selected_layer_and_range_validation(self):
        layers = [object(), object()]
        model = SimpleNamespace(base_model=SimpleNamespace(
            encoder=SimpleNamespace(layer=layers)))
        self.assertIs(select_encoder_layer(model, 1), layers[1])
        for index in (-1, 2):
            with self.assertRaisesRegex(ValueError, "layer index"):
                select_encoder_layer(model, index)

    def test_nonzero_layer_fixtures_cannot_mix_layers(self):
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{name}.npz" for name in
                     ("query", "key", "value", "output")]
            metadata = {
                "checkpoint": "fixture",
                "checkpoint_revision": "revision",
                "activation_calibration": {"sources": ["image"]},
                "preprocessing": {"size": 224},
            }
            for name, path in zip(("query", "key", "value"), paths):
                metadata["operator"] = f"deit.encoder.layer.1.attention.attention.{name}"
                np.savez(path, metadata_json=np.asarray(json.dumps(metadata)),
                         input_scale=np.asarray(0.1), input_zero_point=np.asarray(-3))
            metadata["operator"] = "deit.encoder.layer.1.attention.output.dense"
            np.savez(paths[3], metadata_json=np.asarray(json.dumps(metadata)))
            with patch("prepare_attention_baremetal.build_fixture",
                       return_value={"input": np.array([1], dtype=np.int8)}):
                _, identity = load_fixtures(paths[:3], layer_index=1)
                load_output_fixture(paths[3], identity, layer_index=1)
                with self.assertRaisesRegex(ValueError, "expected operator"):
                    load_fixtures(paths[:3], layer_index=0)
                with self.assertRaisesRegex(ValueError, "expected attention output"):
                    load_output_fixture(paths[3], identity, layer_index=0)

    def test_attention_fixtures_cannot_mix_evaluation_images(self):
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{name}.npz" for name in
                     ("query", "key", "value", "output")]
            metadata = {
                "checkpoint": "fixture", "checkpoint_revision": "revision",
                "activation_calibration": {"sources": ["calibration"]},
                "preprocessing": {}, "evaluation_source": {"source": "image-a"},
            }
            for name, path in zip(("query", "key", "value"), paths):
                metadata["operator"] = f"deit.encoder.layer.0.attention.attention.{name}"
                np.savez(path, metadata_json=np.asarray(json.dumps(metadata)),
                         input_scale=np.asarray(0.1), input_zero_point=np.asarray(0))
            metadata["operator"] = "deit.encoder.layer.0.attention.output.dense"
            metadata["evaluation_source"] = {"source": "image-b"}
            np.savez(paths[3], metadata_json=np.asarray(json.dumps(metadata)))
            with patch("prepare_attention_baremetal.build_fixture",
                       return_value={"input": np.array([1], dtype=np.int8)}):
                _, identity = load_fixtures(paths[:3])
                with self.assertRaisesRegex(ValueError, "evaluation input differs"):
                    load_output_fixture(paths[3], identity)
                metadata["operator"] = "deit.encoder.layer.0.attention.attention.key"
                np.savez(paths[1], metadata_json=np.asarray(json.dumps(metadata)),
                         input_scale=np.asarray(0.1), input_zero_point=np.asarray(0))
                with self.assertRaisesRegex(ValueError, "input differs"):
                    load_fixtures(paths[:3])

    def test_chained_input_requantizes_and_checks_provenance(self):
        previous_meta = {
            "checkpoint": "fixture", "checkpoint_revision": "revision",
            "sources": ["image"], "preprocessing": {"size": 224}, "layer_index": 0,
        }
        current_meta = dict(previous_meta, layer_index=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "output.npz"
            np.savez(path, output=np.array([[-3, 1]], dtype=np.int8),
                     output_scale=np.asarray(0.5), output_zero_point=np.asarray(-1),
                     metadata_json=np.asarray(json.dumps(previous_meta)))
            actual = load_chained_input(path, current_meta, 0.25, 0, (1, 2))
            np.testing.assert_array_equal(actual, [[-4, 4]])
            with self.assertRaisesRegex(ValueError, "immediately preceding"):
                load_chained_input(path, dict(current_meta, layer_index=2), 0.25, 0, (1, 2))
            with self.assertRaisesRegex(ValueError, "inputs differ"):
                load_chained_input(path, dict(current_meta, sources=["other"]), 0.25, 0, (1, 2))
            with self.assertRaisesRegex(ValueError, "evaluation input differs"):
                load_chained_input(path, dict(current_meta, evaluation_source="other"),
                                   0.25, 0, (1, 2))
            with self.assertRaisesRegex(ValueError, "shape or dtype"):
                load_chained_input(path, current_meta, 0.25, 0, (2, 1))

    def test_encoder_chain_checks_runtime_inputs(self):
        metadata = {
            "checkpoint": "fixture", "checkpoint_revision": "revision",
            "sources": ["image"], "preprocessing": {}, "layer_index": 0,
        }
        with TemporaryDirectory() as directory:
            paths = [Path(directory) / f"layer{i}.npz" for i in range(2)]
            values = np.zeros((197, 192), dtype=np.int8)
            for index, path in enumerate(paths):
                metadata["layer_index"] = index
                np.savez(path, input=values, output=values,
                         input_scale=np.asarray(0.5), input_zero_point=np.asarray(0),
                         output_scale=np.asarray(0.5), output_zero_point=np.asarray(0),
                         metadata_json=np.asarray(json.dumps(metadata)))
            self.assertEqual(len(load_chain(paths)), 2)
            values[0, 0] = 1
            np.savez(paths[1], input=values, output=values,
                     input_scale=np.asarray(0.5), input_zero_point=np.asarray(0),
                     output_scale=np.asarray(0.5), output_zero_point=np.asarray(0),
                     metadata_json=np.asarray(json.dumps(metadata)))
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_chain(paths)

    def test_patch_layout_matches_channel_first_convolution(self):
        image = np.arange(3 * 224 * 224, dtype=np.int32).reshape(1, 3, 224, 224)
        patches = image_to_patches(image)
        self.assertEqual(patches.shape, (1, 196, 768))
        for token, row, column in ((0, 0, 0), (1, 0, 16), (14, 16, 0)):
            np.testing.assert_array_equal(
                patches[0, token], image[0, :, row:row + 16, column:column + 16].reshape(-1))
        with self.assertRaisesRegex(ValueError, "NCHW"):
            image_to_patches(np.zeros((1, 224, 224, 3)))

    def test_baremetal_fixture_rounding_and_zero_point(self):
        inputs = np.zeros((197, 192), dtype=np.int8)
        inputs[0, 0], inputs[1, 0] = 4, -4
        weights = np.zeros((192, 192), dtype=np.int8)
        weights[:, 0] = 2
        bias = np.zeros(192, dtype=np.int32)
        zero_point = np.asarray(-3, dtype=np.int32)
        reference = np.zeros((197, 192), dtype=np.float32)
        reference[0, 0], reference[1, 0] = 1.0, -1.0
        arrays = {
            "input_q": inputs,
            "weight_q": weights,
            "bias_q": bias,
            "input_zero_point": zero_point,
            "input_scale": np.asarray(0.25, dtype=np.float32),
            "weight_scales": np.full(192, 0.5, dtype=np.float32),
            "output_float_reference": reference,
            "accumulators": linear_int32_reference(
                inputs, weights, bias, int(zero_point)
            ),
        }
        fixture = build_fixture(arrays)
        scale = 0.25 * 0.5 / fixture["summary"]["output_scale"]
        for token in (0, 1, 2):
            expected = fixed_point_requantize(
                int(arrays["accumulators"][token, 0]), scale,
                fixture["output_zero_point"],
            )
            self.assertEqual(int(fixture["expected"][token, 0]), expected)
        self.assertEqual(int(fixture["offsets"][0]), 6)

        arrays["accumulators"] = arrays["accumulators"].copy()
        arrays["accumulators"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "accumulators do not match"):
            build_fixture(arrays)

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
