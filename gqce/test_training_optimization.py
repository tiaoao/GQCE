"""Equivalence, cache safety, optimizer policy and staged selection regressions."""

import unittest
import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import dgl
import numpy as np
import torch

from build_data import build_molecular_graph
from fixed_excitation import NodeRotations, bounded_generator, rotation_layout
from graph_utils import collate_molgraphs
from inference import graph_forward
from gqce_model import GQCE
from local_quantum_encoder import LocalRBSGraphEncoder, prepare_graph_layout
from search_circuit import multifidelity_search
from ppb_training import build_optimizer, classification_weights

torch.set_num_threads(1)


class OptimizationTests(unittest.TestCase):
    def test_sparse_generator_normalization_matches_dense_values_and_gradients(self):
        for dtype in (torch.float32, torch.float64):
            for k in (1, 2, 3, 4):
                states, pairs, _, transitions = rotation_layout(4, k)
                indices = torch.tensor(transitions, dtype=torch.long).reshape(-1, 3).T
                for zero in (False, True):
                    torch.manual_seed(55 + k)
                    coefficients = (torch.zeros(2, len(pairs), dtype=dtype) if zero else
                                    torch.randn(2, len(pairs), dtype=dtype)).requires_grad_()
                    source, target, index = indices
                    dense = coefficients.new_zeros(2, len(states), len(states))
                    dense[:, target, source] = coefficients[:, index]
                    dense[:, source, target] = -coefficients[:, index]
                    expected = bounded_generator(dense)
                    actual = LocalRBSGraphEncoder._generator(coefficients, indices, len(states))
                    tol = 2e-6 if dtype == torch.float32 else 2e-12
                    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
                    weights = torch.randn_like(expected)
                    left = torch.autograd.grad((expected * weights).sum(), coefficients)[0]
                    right = torch.autograd.grad((actual * weights).sum(), coefficients)[0]
                    torch.testing.assert_close(left, right, atol=tol * 10, rtol=tol * 10)

    def test_exact_atomic_rotations_match_dense_outputs_and_all_gradients(self):
        for operator in ("quantum", "dephased"):
            for k in (1, 2, 3, 4):
                torch.manual_seed(341 + k)
                model = LocalRBSGraphEncoder(
                    4, excitations=k, n_layers=3, operator=operator
                ).double()
                # Different signs and an active normalization exercise the original
                # maximum absolute row-sum scaling, not an independently chosen norm.
                features = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
                relations = torch.tensor([[0, -1, 2], [1, 3, -1]])
                dense = model.circuit(*model.prepare_patch(features, relations))
                prepared = model.prepare_patch(features, relations, exact_nodes=True)
                self.assertIsInstance(prepared[1], NodeRotations)
                fast = model.circuit(*prepared)
                torch.testing.assert_close(
                    dense.probabilities, fast.probabilities, atol=2e-12, rtol=2e-11
                )
                if dense.amplitudes is not None:
                    torch.testing.assert_close(
                        dense.amplitudes, fast.amplitudes, atol=2e-12, rtol=2e-11
                    )
                targets = torch.randn_like(dense.probabilities)
                parameters = [features, *[p for p in model.parameters() if p.requires_grad]]
                grad_dense = torch.autograd.grad(
                    (dense.probabilities * targets).sum(), parameters, allow_unused=True
                )
                grad_fast = torch.autograd.grad(
                    (fast.probabilities * targets).sum(), parameters, allow_unused=True
                )
                for left, right in zip(grad_dense, grad_fast):
                    if left is None or right is None:
                        self.assertIs(left, right)
                    else:
                        torch.testing.assert_close(left, right, atol=2e-11, rtol=2e-9)

    def test_normalized_large_atomic_coefficients_match_dense(self):
        model = LocalRBSGraphEncoder(4, excitations=3).double()
        with torch.no_grad():
            model.node_conditioner[-1].weight.zero_()
            model.node_conditioner[-1].bias.fill_(2.0)
        features = torch.randn(1, 5, 4, dtype=torch.float64)
        relations = torch.full((1, 10), -1, dtype=torch.long)
        dense = model.circuit(*model.prepare_patch(features, relations))
        fast = model.circuit(*model.prepare_patch(features, relations, exact_nodes=True))
        torch.testing.assert_close(dense.amplitudes, fast.amplitudes, atol=2e-12, rtol=2e-11)

    def test_prepared_batches_skip_topology_reconstruction_and_preserve_predictions(self):
        graphs = [build_molecular_graph(s, []) for s in ("CCO", "CCN")]
        model = GQCE().eval()
        with torch.no_grad():
            reference = graph_forward(model, dgl.batch(graphs), "cpu")
        for graph in graphs:
            model.local_qmp.prepare_graph(graph)
        records = [(str(i), graph, 0.5, [], "") for i, graph in enumerate(graphs)]
        _, batch, *_ = collate_molgraphs(records)
        with patch(
            "local_quantum_encoder.graph_patch_groups",
            side_effect=AssertionError("topology rebuilt"),
        ):
            with torch.no_grad(), patch("torch.matrix_exp", wraps=torch.matrix_exp) as exponentials:
                actual = graph_forward(model, batch, "cpu")
                self.assertEqual(exponentials.call_count, 4)  # T=2, L=2: bond exponentials only.
        torch.testing.assert_close(reference, actual)
        before = prepare_graph_layout(graphs[0], 6, 10, 4)
        graphs[0].edata["edge"].fill_(7)
        after = prepare_graph_layout(graphs[0], 6, 10, 4)
        self.assertIsNot(before, after)
        self.assertTrue(torch.any(after[3][2] == 7))

    def test_adamw_decays_only_linear_weights(self):
        model = GQCE()
        optimizer = build_optimizer(model, 0.001, 1e-4)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        policy = {
            id(p): group["weight_decay"]
            for group in optimizer.param_groups
            for p in group["params"]
        }
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                self.assertEqual(policy[id(module.weight)], 1e-4)
                if module.bias is not None:
                    self.assertEqual(policy[id(module.bias)], 0)
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.Embedding)):
                for parameter in module.parameters():
                    self.assertEqual(policy[id(parameter)], 0)
        self.assertEqual(policy[id(model.local_qmp.circuit.schedule)], 0)
        self.assertEqual(
            sum(len(g["params"]) for g in optimizer.param_groups), len(list(model.parameters()))
        )
        self.assertEqual(sum(p.numel() for p in model.parameters()), 241308)
        for update in model.node_updates:
            self.assertEqual(policy[id(update.gate_logit)], 0)

    def test_sqrt_weights_use_training_counts(self):
        counts = [943, 1367, 2051, 574]
        np.testing.assert_allclose(
            classification_weights(counts, "sqrt_balanced"),
            np.sqrt(4935 / (4 * np.array(counts))),
            rtol=1e-6,
        )
        self.assertIsNone(classification_weights([0, 1, 1, 1], "none"))
        with self.assertRaises(ValueError):
            classification_weights([0, 1, 1, 1], "sqrt_balanced")

    def test_sequential_search_reuses_l2_and_completed_jobs(self):
        calls = []

        def run(k, layers, settings, budget):
            self.assertFalse(settings["evaluate_test"])
            calls.append((k, layers))
            score = 0.7 - abs(k - 2) * 0.02 - abs(layers - 3) * 0.01
            return dict(epoch=budget, complete=True, history=[dict(epoch=1, macro_f1=score)])

        settings = dict(evaluate_test=False, num_epochs=1)
        trials, selected = multifidelity_search(settings, run)
        self.assertEqual(calls, [(1, 2), (2, 2), (3, 2), (2, 1), (2, 3)])
        self.assertEqual((selected["k"], selected["layers"]), (2, 3))
        calls.clear()
        trials, selected = multifidelity_search(settings, run, completed=trials, max_layers=4)
        self.assertEqual(calls, [(2, 4)])
        calls.clear()
        _, repeated = multifidelity_search(settings, run, completed=trials, max_layers=4)
        self.assertEqual(repeated["layers"], 3)
        self.assertEqual(calls, [])

    def test_search_cli_trains_five_trials_without_test_exports_and_reuses_results(self):
        import experiment_config
        import search_circuit
        import ppb_training
        from test_ppb_classification import fixture

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            arguments = [
                "search_circuit.py",
                "--task_name",
                "fixture",
                "--head_type",
                "softmax",
                "--device",
                "cpu",
                "--num_epochs",
                "1",
                "--execute",
                "--output",
                str(root / "search"),
            ]
            with (
                patch.object(search_circuit, "PROJECT_ROOT", root),
                patch.object(ppb_training, "PROJECT_ROOT", root),
                patch.object(experiment_config, "PROJECT_ROOT", root),
                patch("sys.argv", arguments),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                search_circuit.main()
                payload = json.loads(
                    next((root / "search").glob("search-*.json")).read_text(encoding="utf-8")
                )
                self.assertEqual(len(payload["trials"]), 5)
                self.assertFalse(payload["identity"]["settings"]["evaluate_test"])
                self.assertFalse(list((root / "prediction").rglob("*_test_prediction.csv")))
                with patch.object(
                    ppb_training,
                    "train_classifier",
                    side_effect=AssertionError("completed trial rerun"),
                ):
                    search_circuit.main()


if __name__ == "__main__":
    unittest.main()
