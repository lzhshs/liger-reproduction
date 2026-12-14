"""CPU regressions for expanded formulas, chunked gradients and decoder integration."""

import copy
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from expanded_reference import (REFERENCE, chunked_linear_ce_reference, cross_entropy_reference,
                                geglu_reference, layernorm_math_reference, layernorm_reference,
                                linear_ce_reference, rope_reference)
from expanded_ops import candidates, default_config, paper_chunk_size
from expanded_suite import assert_component_close, check_operator
from expanded_ops import make_case
from lm_training import ModelConfig, SmallLanguageModel, batches_from_tokens


class ExpandedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_layernorm_matches_native_and_gradcheck(self):
        x = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
        w = torch.randn(5, dtype=torch.float64, requires_grad=True)
        b = torch.randn(5, dtype=torch.float64, requires_grad=True)
        torch.testing.assert_close(layernorm_reference(x, w, b), F.layer_norm(x, (5,), w, b, 1e-6))
        self.assertTrue(torch.autograd.gradcheck(layernorm_reference, (x, w, b)))

    def test_geglu_gradcheck(self):
        a = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
        b = torch.randn_like(a, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(geglu_reference, (a, b)))

    def test_rope_grouped_heads_and_inverse(self):
        q = torch.randn(2, 4, 7, 6, dtype=torch.float64, requires_grad=True)
        k = torch.randn(2, 2, 7, 6, dtype=torch.float64, requires_grad=True)
        angle = torch.randn(2, 7, 3, dtype=torch.float64)
        angle = torch.cat((angle, angle), -1)
        rotated = rope_reference(q, k, angle.cos(), angle.sin())
        recovered = rope_reference(*rotated, angle.cos(), -angle.sin())
        for actual, original in zip(recovered, (q, k)):
            torch.testing.assert_close(actual, original, rtol=1e-12, atol=1e-12)
        grad_q, grad_k = torch.randn_like(q), torch.randn_like(k)
        gradients = torch.autograd.grad(rotated, (q, k), (grad_q, grad_k))
        expected = rope_reference(grad_q, grad_k, angle.cos(), -angle.sin())
        for actual, reference in zip(gradients, expected):
            torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)

    def test_chunked_loss_matches_full_gradients(self):
        for chunk_size in (1, 4, 6, 32):
            x = torch.randn(17, 7, dtype=torch.float64, requires_grad=True)
            w = torch.randn(23, 7, dtype=torch.float64, requires_grad=True)
            target = torch.randint(23, (17,))
            target[::5] = -100
            reference = linear_ce_reference(x, w, target)
            actual = chunked_linear_ce_reference(x, w, target, chunk_size=chunk_size)
            torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
            expected_grads = torch.autograd.grad(reference * 0.37, (x, w))
            actual_grads = torch.autograd.grad(actual * 0.37, (x, w), retain_graph=True)
            again = torch.autograd.grad(actual * 1.7, (x, w))
            for value, expected, repeated in zip(actual_grads, expected_grads, again):
                torch.testing.assert_close(value, expected, rtol=1e-11, atol=1e-12)
                torch.testing.assert_close(repeated, expected * (1.7 / 0.37), rtol=1e-11, atol=1e-12)

    def test_chunked_loss_finite_difference(self):
        x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
        w = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
        target = torch.tensor([1, -100, 6])
        fn = lambda a, b: chunked_linear_ce_reference(a, b, target, chunk_size=2)
        self.assertTrue(torch.autograd.gradcheck(fn, (x, w)))

    def test_all_ignored_and_frozen_weight(self):
        x = torch.randn(5, 3, dtype=torch.float64, requires_grad=True)
        w = torch.randn(7, 3, dtype=torch.float64)
        ignored = torch.full((5,), -100, dtype=torch.long)
        actual = chunked_linear_ce_reference(x, w, ignored, chunk_size=2)
        self.assertTrue(torch.isnan(actual))
        (gradient,) = torch.autograd.grad(actual, (x,))
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))
        target = torch.arange(5)
        actual = chunked_linear_ce_reference(x, w, target, chunk_size=2)
        expected = linear_ce_reference(x, w, target)
        torch.testing.assert_close(torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0])

    def test_large_logit_shift_invariance(self):
        logits = torch.randn(7, 19, dtype=torch.float64, requires_grad=True)
        target = torch.arange(7)
        torch.testing.assert_close(cross_entropy_reference(logits, target), cross_entropy_reference(logits + 10000, target), rtol=1e-10, atol=1e-10)

    def test_paper_chunk_rule_and_search_space(self):
        self.assertEqual(paper_chunk_size(16384, 4096, 32000), 2048)
        inputs = (torch.empty(17, 64), torch.empty(4096, 64), torch.zeros(17, dtype=torch.long))
        space = candidates("linear_ce", inputs)
        self.assertIn(default_config("linear_ce", inputs), space)
        self.assertTrue(all(c["chunk_size"] <= 17 for c in space))

    def test_next_token_window_with_exact_length(self):
        batches = batches_from_tokens(torch.tensor([1, 2, 3, 4]), count=1, batch_size=1,
                                      seq_len=3, seed=1, device="cpu")
        torch.testing.assert_close(batches[0][0], torch.tensor([[1, 2, 3]]))
        torch.testing.assert_close(batches[0][1], torch.tensor([[2, 3, 4]]))

    def test_loss_gradient_check_detects_missing_small_terms(self):
        expected = torch.full((1, 131072), 1e-3 / 131071)
        expected[0, 0] = -1e-3
        incomplete = torch.zeros_like(expected)
        incomplete[0, 0] = -1e-3
        torch.testing.assert_close(incomplete, expected, rtol=3e-4, atol=1e-6)
        with self.assertRaises(AssertionError):
            assert_component_close("cross_entropy", 1, incomplete, expected, torch.float32)
        assert_component_close("cross_entropy", 1, expected, expected, torch.float32)

    def test_layernorm_oracle_preserves_high_precision_gradient(self):
        x = (torch.randn(33, 769, dtype=torch.float16) * 100).requires_grad_(True)
        w = torch.randn(769, dtype=torch.float16, requires_grad=True)
        b = torch.randn(769, dtype=torch.float16, requires_grad=True)
        output = layernorm_math_reference(x, w, b)
        dy = torch.full_like(output, .37)
        _, dw, db = torch.autograd.grad(output, (x, w, b), dy)
        values = x.detach().double()
        centered = values - values.mean(-1, keepdim=True)
        normalized = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + 1e-6)
        expected_dw = (dy.double() * normalized).sum(0).half()
        torch.testing.assert_close(dw, expected_dw, rtol=0, atol=0)
        torch.testing.assert_close(db, dy.double().sum(0).half(), rtol=0, atol=0)

    def test_half_layernorm_cancellation_and_material_errors(self):
        reference = torch.tensor([4., -3., .0159], dtype=torch.float16)
        rounded = reference.clone()
        rounded[-1] += .00235
        self.assertFalse(torch.isclose(rounded, reference, rtol=.02, atol=.002).all())
        assert_component_close("layernorm", 2, rounded, reference, torch.float16)
        with self.assertRaises(AssertionError):
            assert_component_close("rmsnorm", 2, rounded, reference, torch.float16)
        with self.assertRaises(AssertionError):
            assert_component_close("layernorm", 2, rounded.float(), reference.float(), torch.float32)
        corrupted = reference.clone()
        corrupted[-1] += .05
        with self.assertRaises(AssertionError):
            assert_component_close("layernorm", 2, corrupted, reference, torch.float16)
        with self.assertRaises(AssertionError):
            assert_component_close("layernorm", 2, torch.zeros_like(reference), reference, torch.float16)
        with self.assertRaises(AssertionError):
            assert_component_close("layernorm", 2, torch.ones_like(reference) * .001,
                                   torch.zeros_like(reference), torch.float16)
        assert_component_close("layernorm", 1, rounded, reference, torch.float16)

    def test_failed_comparison_is_saved_with_inputs(self):
        def cpu_case(op, shape, dtype):
            return make_case(op, shape, dtype, device="cpu")
        def broken(x, w, b):
            return layernorm_math_reference(x, w, b) + 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "correctness_layernorm.csv"
            with patch("expanded_suite.make_case", side_effect=cpu_case), \
                 patch("expanded_suite.correctness_shapes", return_value=[(3, 7)]):
                with self.assertRaises(AssertionError):
                    check_operator("layernorm", {"broken": broken}, [torch.float32], path)
            saved = torch.load(Path(directory) / "failure_case.pt", weights_only=True)
            self.assertEqual(saved["record"]["provider"], "broken")
            self.assertFalse(saved["record"]["passed"])
            self.assertEqual(saved["inputs"][0].shape, (3, 7))
            torch.testing.assert_close(saved["actual"] - saved["reference"], torch.ones(3, 7))
            with path.open() as handle:
                records = list(csv.DictReader(handle))
            self.assertEqual(records[-1]["passed"], "False")

    def test_check_only_does_not_start_benchmarks(self):
        import expanded_suite

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "checks"
            cache = Path(directory) / "cache.json"
            arguments = ["expanded_suite.py", "--check-only", "--autotune", "--out", str(output), "--cache", str(cache)]
            def checked(op, functions, dtypes, path):
                return [{"op": op, "passed": True}]
            with (
                patch.object(sys, "argv", arguments), patch.object(expanded_suite, "require_cuda"),
                patch.object(expanded_suite, "context_metadata", return_value={"gpu": "CPU_TEST_FIXTURE"}),
                patch.object(expanded_suite, "official_functions", return_value=REFERENCE),
                patch.object(expanded_suite, "check_operator", side_effect=checked) as checker,
                patch.object(expanded_suite, "additional_loss_checks") as loss_checks,
                patch.object(expanded_suite, "case_shapes") as shapes,
                patch.object(expanded_suite, "measure") as measure,
                patch.object(expanded_suite, "tune_operator") as tune,
                patch.object(expanded_suite.subprocess, "check_output", return_value="fixture==1\n"),
                contextlib.redirect_stdout(io.StringIO())
            ):
                expanded_suite.main()
            self.assertEqual(checker.call_count, 7)
            loss_checks.assert_called_once()
            shapes.assert_not_called()
            measure.assert_not_called()
            tune.assert_not_called()
            metadata = json.loads((output / "environment.json").read_text())
            self.assertEqual(metadata["status"], "passed")
            self.assertTrue(metadata["check_only"])
            self.assertFalse(metadata["autotune"])
            self.assertFalse((output / "benchmark.csv").exists())
            self.assertTrue((output / "summary.md").exists())

    def test_real_decoder_gradient_and_updates(self):
        torch.set_num_threads(2)
        for norm, activation in (("rmsnorm", "swiglu"), ("layernorm", "geglu")):
            config = ModelConfig(vocab_size=97, width=32, intermediate=64, layers=2, heads=4, kv_heads=2,
                                 norm=norm, activation=activation)
            reference_ops = dict(REFERENCE)
            chunked_ops = dict(REFERENCE)
            chunked_ops["linear_ce"] = lambda x, w, y: chunked_linear_ce_reference(x, w, y, chunk_size=3)
            reference = SmallLanguageModel(config, reference_ops)
            chunked = SmallLanguageModel(config, chunked_ops)
            chunked.load_state_dict(copy.deepcopy(reference.state_dict()))
            optimizers = [torch.optim.AdamW(model.parameters(), lr=1e-3) for model in (reference, chunked)]
            tokens = torch.randint(97, (2, 9))
            x, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
            for _ in range(4):
                losses = []
                for model, optimizer in zip((reference, chunked), optimizers):
                    optimizer.zero_grad(set_to_none=True)
                    loss = model(x, y)
                    loss.backward()
                    optimizer.step()
                    losses.append(loss.detach())
                torch.testing.assert_close(losses[0], losses[1], rtol=2e-5, atol=2e-6)
            for actual, expected in zip(chunked.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-5)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ExpandedTests))
    output = Path("archive/validation/validation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"tests_run": result.testsRun, "passed": result.wasSuccessful(),
                                  "scope": "CPU mathematics, chunked FLCE and tiny decoder training",
                                  "new_cuda_kernels_verified": False}, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
