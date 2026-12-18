"""Independent physics, symmetry, gradients and training tests for the RBS encoder."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import dgl
import numpy as np
import pandas as pd
import torch

from build_data import build_molecular_graph
from experiment_config import build_run_id, load_run_config
from fixed_excitation import (
    FixedExcitationCircuit,
    occupation_basis,
    state_qfim,
    bounded_generator,
    CircuitResult,
)
from gqce_model import (
    GQCE,
    RGCN,
    RGCNLayer,
    MaskedSumAndMean,
)
from graph_utils import set_random_seed
from model_schema import GRAPH_DATA_TAG
from local_quantum_encoder import LocalRBSGraphEncoder, molecular_patches
from model_factory import build_model_from_run_args

torch.set_num_threads(1)


def graph_for(smiles):
    return build_molecular_graph(smiles, [])


def predict(model, graph):
    return model(
        graph,
        graph.ndata["node"],
        graph.edata["edge"],
        graph.ndata["smask"].unsqueeze(-1),
    )[0]


def patch_inputs(n_atoms=3, channels=4):
    features = torch.randn(1, n_atoms, channels, dtype=torch.float64)
    relations = torch.tensor(
        [[i % 4 if j == i + 1 else -1 for i, j in combinations(range(n_atoms), 2)]],
        dtype=torch.long,
    )
    return features, relations


def embedded(matrix, site, n_qubits):
    result = torch.ones(1, 1, dtype=torch.float64)
    for index in range(n_qubits):
        result = torch.kron(result, matrix if index == site else torch.eye(2, dtype=torch.float64))
    return result


class CircuitPhysicsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_rbs_sign_and_number_conservation_in_full_space(self):
        lower = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
        a, b = embedded(lower, 0, 2), embedded(lower, 1, 2)
        generator = a @ b.T - a.T @ b
        theta = 0.37
        expected = torch.eye(4, dtype=torch.float64)
        expected[1:3, 1:3] = torch.tensor(
            [[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(torch.matrix_exp(theta * generator), expected)
        number = torch.diag(torch.tensor([0.0, 1.0, 1.0, 2.0], dtype=torch.float64))
        torch.testing.assert_close(generator @ number, number @ generator)

    def test_reduced_generators_match_independent_full_hilbert_space(self):
        n_atoms, n_qubits, k = 3, 6, 2
        model = LocalRBSGraphEncoder(4, excitations=k).double()
        reference = torch.zeros(1, n_atoms, 4, dtype=torch.float64)
        incidence, pairs, nodes, edges = model._basis(n_atoms, reference)
        node_coefficients = torch.tensor([[0.2, -0.5, 0.7]], dtype=torch.float64)
        edge_coefficients = torch.tensor([[0.3, 0.0, -0.6]], dtype=torch.float64)
        lower = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
        annihilation = [embedded(lower, site, n_qubits) for site in range(n_qubits)]

        def rbs(p, q):
            return annihilation[p] @ annihilation[q].T - annihilation[p].T @ annihilation[q]

        full_node = sum(node_coefficients[0, i] * rbs(2 * i, 2 * i + 1) for i in range(n_atoms))
        full_edge = sum(
            edge_coefficients[0, e] * (rbs(2 * i, 2 * j + 1) + rbs(2 * j, 2 * i + 1))
            for e, (i, j) in enumerate(pairs.T.tolist())
        )
        number = sum(
            embedded(
                torch.diag(torch.tensor([0.0, 1.0], dtype=torch.float64)),
                site,
                n_qubits,
            )
            for site in range(n_qubits)
        )
        selected = torch.tensor(
            [sum(1 << (n_qubits - 1 - i) for i in state) for state in occupation_basis(n_qubits, k)]
        )
        for coefficients, transitions, full in (
            (node_coefficients, nodes, full_node),
            (edge_coefficients, edges, full_edge),
        ):
            torch.testing.assert_close(full @ number, number @ full)
            reduced = full[selected][:, selected]
            actual = model._generator(coefficients, transitions, incidence.shape[0])[0]
            torch.testing.assert_close(actual, bounded_generator(reduced))
            # Normalize the full operator using the *sector* scale, then evolve.
            scale = reduced.abs().sum(-1).max().clamp_min(1)
            full_state = torch.zeros(1 << n_qubits, dtype=torch.float64)
            full_state[selected] = 1 / math.sqrt(selected.numel())
            evolved = torch.matrix_exp(0.41 * full / scale) @ full_state
            torch.testing.assert_close(
                evolved[selected],
                torch.matrix_exp(0.41 * actual) @ full_state[selected],
            )
            outside = evolved.clone()
            outside[selected] = 0
            torch.testing.assert_close(outside, torch.zeros_like(outside))

    def test_sector_dimension_orthogonality_norm_and_occupancy(self):
        for k in (1, 2, 3, 4):
            model = LocalRBSGraphEncoder(4, excitations=k).double()
            features, relations = patch_inputs()
            initial, node, edge = model.prepare_patch(features, relations)
            self.assertEqual(initial.shape[-1], math.comb(6, k))
            incidence = model._basis(3, features)[0]
            for generator in (node, edge):
                torch.testing.assert_close(generator, -generator.transpose(-1, -2))
                unitary = torch.matrix_exp(0.7 * generator)
                torch.testing.assert_close(
                    unitary.transpose(-1, -2) @ unitary,
                    torch.eye(initial.shape[-1], dtype=torch.float64).unsqueeze(0),
                )
                self.assertLessEqual(torch.linalg.matrix_norm(generator, ord=2).item(), 1 + 1e-12)
            result = model.circuit(initial, node, edge)
            torch.testing.assert_close(
                result.probabilities.sum(-1), torch.ones(1, dtype=torch.float64)
            )
            torch.testing.assert_close(
                (result.probabilities @ incidence).sum(-1),
                torch.tensor([float(k)], dtype=torch.float64),
            )

    def test_dephasing_matches_explicit_density_matrices(self):
        quantum = LocalRBSGraphEncoder(4).double()
        dephased = LocalRBSGraphEncoder(4, operator="dephased").double()
        dephased.load_state_dict(quantum.state_dict(), strict=True)
        initial, node, edge = quantum.prepare_patch(*patch_inputs())
        density = initial[0, :, None] @ initial[0, None, :]
        for alpha, beta in math.pi * quantum.circuit.schedule.tanh():
            for angle, generator in ((alpha, node[0]), (beta, edge[0])):
                unitary = torch.matrix_exp(angle * generator)
                density = unitary @ density @ unitary.T
                density = torch.diag(density.diag())
        result = dephased.circuit(initial, node, edge)
        torch.testing.assert_close(result.probabilities[0], density.diag())
        self.assertIsNone(result.amplitudes)
        self.assertGreater(
            (quantum.circuit(initial, node, edge).probabilities - result.probabilities).abs().max(),
            1e-6,
        )
        self.assertEqual(
            sum(p.numel() for p in quantum.parameters()),
            sum(p.numel() for p in dephased.parameters()),
        )

    def test_coherent_readout_matches_operator_and_rotated_measurement(self):
        model = LocalRBSGraphEncoder(4).double()
        features, relations = patch_inputs()
        result = model.circuit(*model.prepare_patch(features, relations))
        incidence, _, transitions, _ = model._basis(3, features)
        source, target, atoms = transitions
        coherent = torch.zeros(4, dtype=torch.float64)
        for atom in range(3):
            operator = torch.zeros(incidence.shape[0], incidence.shape[0], dtype=torch.float64)
            selected = atoms == atom
            operator[source[selected], target[selected]] = 1
            operator[target[selected], source[selected]] = 1
            value = result.amplitudes[0] @ operator @ result.amplitudes[0]
            generator = torch.zeros_like(operator)
            generator[target[selected], source[selected]] = 1
            generator[source[selected], target[selected]] = -1
            rotated = torch.matrix_exp(math.pi / 4 * generator) @ result.amplitudes[0]
            measured = rotated.square() @ (incidence[:, 2 * atom + 1] - incidence[:, 2 * atom])
            torch.testing.assert_close(value, measured)
            coherent += value * features[0, atom] / model.excitations
        observable = model.observable_features(features, result)
        torch.testing.assert_close(observable[0, 16:20], coherent)
        classical = model.observable_features(features, CircuitResult(result.probabilities, None))
        torch.testing.assert_close(classical[0, 16:20], torch.zeros_like(coherent))

    def test_feature_gradcheck_and_schedule_finite_difference(self):
        model = LocalRBSGraphEncoder(2, n_layers=1).double()
        features, relations = patch_inputs(channels=2)
        features.requires_grad_()
        weights = torch.arange(15, dtype=torch.float64)

        def objective(value):
            return (
                model.circuit(*model.prepare_patch(value, relations)).probabilities * weights
            ).sum()

        self.assertTrue(torch.autograd.gradcheck(objective, (features,), atol=1e-5, rtol=1e-3))
        objective(features).backward()
        for column in (0, 1):
            actual = model.circuit.schedule.grad[0, column].item()
            original = model.circuit.schedule[0, column].item()
            values = []
            with torch.no_grad():
                for delta in (1e-5, -1e-5):
                    model.circuit.schedule[0, column] = original + delta
                    values.append(objective(features).item())
                model.circuit.schedule[0, column] = original
            self.assertAlmostEqual(actual, (values[0] - values[1]) / 2e-5, places=6)

    def test_occupation_only_ablation_keeps_dynamics_and_parameter_budget(self):
        full = LocalRBSGraphEncoder(4).double()
        occupations_only = LocalRBSGraphEncoder(4, coherence_readout=False).double()
        occupations_only.load_state_dict(full.state_dict(), strict=True)
        features, relations = patch_inputs()
        result = full.circuit(*full.prepare_patch(features, relations))
        reference = full.observable_features(features, result)
        ablated = occupations_only.observable_features(features, result)
        torch.testing.assert_close(ablated[:, :16], reference[:, :16])
        torch.testing.assert_close(ablated[:, 20:], reference[:, 20:])
        torch.testing.assert_close(ablated[:, 16:20], torch.zeros(1, 4, dtype=torch.float64))
        self.assertGreater(reference[:, 16:20].abs().max(), 1e-8)

    def test_qfim_known_rotation_and_positive_semidefiniteness(self):
        parameters = torch.tensor([0.31], dtype=torch.float64)
        qfim = state_qfim(lambda p: torch.stack((p[0].cos(), p[0].sin())), parameters)
        torch.testing.assert_close(qfim, torch.tensor([[4.0]], dtype=torch.float64))
        model = LocalRBSGraphEncoder(4).double()
        initial, node, edge = (value.detach() for value in model.prepare_patch(*patch_inputs()))

        def function(p):
            return FixedExcitationCircuit.coherent_state(initial, node, edge, p)[0]

        qfim = state_qfim(function, model.circuit.schedule.detach())
        self.assertGreaterEqual(torch.linalg.eigvalsh(qfim).min().item(), -1e-10)
        self.assertLessEqual(torch.linalg.matrix_rank(qfim).item(), min(4, initial.shape[-1] - 1))

    def test_identity_fixed_schedule_and_dtype_cache(self):
        identity = LocalRBSGraphEncoder(4, operator="identity").double()
        self.assertFalse(hasattr(identity, "node_conditioner"))
        self.assertFalse(hasattr(identity.circuit, "schedule"))
        prepared = identity.prepare_patch(*patch_inputs())
        torch.testing.assert_close(identity.circuit(*prepared).amplitudes, prepared[0])
        model = LocalRBSGraphEncoder(4, trainable_schedule=False)
        self.assertIn("schedule", dict(model.circuit.named_buffers()))
        self.assertNotIn("schedule", dict(model.circuit.named_parameters()))
        features, relations = patch_inputs()
        model.prepare_patch(features.float(), relations)
        self.assertTrue(model._tensor_cache)
        model.double()
        self.assertFalse(model._tensor_cache)
        self.assertEqual(model.prepare_patch(features, relations)[0].dtype, torch.float64)


class GraphModelTests(unittest.TestCase):
    def setUp(self):
        set_random_seed(21)

    def test_quantum_model_has_no_rgcn_and_common_initialization_matches(self):
        models = {}
        for operator in ("identity", "dephased", "quantum"):
            set_random_seed(21)
            model = GQCE(atom_hidden_feats=8, node_out_feats=16, local_operator=operator)
            models[operator] = model
            self.assertFalse(any(isinstance(layer, RGCNLayer) for layer in model.modules()))
        baseline = RGCN(40, [8, 8, 16])
        self.assertEqual(sum(isinstance(layer, RGCNLayer) for layer in baseline.modules()), 3)
        reference = models["quantum"].state_dict()
        for model in models.values():
            for name, value in model.state_dict().items():
                if name.startswith(("atom_encoder.", "graph_encoder.readout.", "classical_head.")):
                    torch.testing.assert_close(value, reference[name])

    def test_node_equivariance_and_prediction_invariance_for_all_k(self):
        graph = graph_for("CC(C)CO")
        count = graph.num_nodes()
        permutation = torch.tensor([3, 0, 4, 1, 2])
        inverse = torch.argsort(permutation)
        source, target = graph.edges()
        permuted = dgl.graph((inverse[source], inverse[target]), num_nodes=count)
        for key, value in graph.ndata.items():
            graph.ndata[key] = value.double()
            permuted.ndata[key] = graph.ndata[key][permutation]
        permuted.edata["edge"] = graph.edata["edge"]
        for k in (1, 2, 3, 4):
            model = (
                GQCE(
                    atom_hidden_feats=4,
                    node_out_feats=8,
                    local_qmp_excitations=k,
                    local_qmp_dropout=0,
                    head_dropout=0,
                )
                .double()
                .eval()
            )
            with torch.no_grad():
                torch.testing.assert_close(
                    model.encode_nodes(graph, graph.ndata["node"], graph.edata["edge"])[
                        permutation
                    ],
                    model.encode_nodes(permuted, permuted.ndata["node"], permuted.edata["edge"]),
                    atol=1e-10,
                    rtol=1e-10,
                )
                torch.testing.assert_close(
                    predict(model, graph),
                    predict(model, permuted),
                    atol=1e-10,
                    rtol=1e-10,
                )

    def test_edge_order_and_direction_do_not_change_prediction(self):
        graph = graph_for("CCOC")
        source, target = graph.edges()
        order = torch.randperm(graph.num_edges())
        permuted = dgl.graph((target[order], source[order]), num_nodes=graph.num_nodes())
        for key, value in graph.ndata.items():
            permuted.ndata[key] = value
        permuted.edata["edge"] = graph.edata["edge"][order]
        model = GQCE(atom_hidden_feats=4, node_out_feats=8).eval()
        with torch.no_grad():
            torch.testing.assert_close(predict(model, graph), predict(model, permuted))

    def test_batch_independence_and_isolated_atoms(self):
        model = GQCE(atom_hidden_feats=8, node_out_feats=16, head_dropout=0).eval()
        graphs = [graph_for(s) for s in ("CCCO", "c1ccccc1", "[He]", "CC")]
        with torch.no_grad():
            expected = torch.cat([predict(model, graph) for graph in graphs])
            torch.testing.assert_close(
                predict(model, dgl.batch(graphs)), expected, atol=2e-6, rtol=2e-6
            )
        model.train()
        predict(model, graphs[2]).sum().backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        )

    def test_all_operators_backward_and_nonzero_quantum_schedule_gradient(self):
        graph = dgl.batch([graph_for("CCCO"), graph_for("CCNCC")])
        for operator in ("quantum", "dephased", "identity"):
            model = GQCE(atom_hidden_feats=8, node_out_feats=16, local_operator=operator)
            predict(model, graph).square().sum().backward()
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            )
            if operator != "identity":
                self.assertGreater(model.graph_encoder.circuit.schedule.grad.abs().max(), 1e-8)
        baseline = RGCN(40, [8, 8, 16])
        predict(baseline, graph).sum().backward()

    def test_complete_shells_disconnected_patches_and_resource_guard(self):
        star = tuple((0, i, 0) for i in range(1, 13))
        patches = molecular_patches(13, star)
        self.assertEqual(len(patches), 13)
        self.assertEqual(len(patches[0][1]), 13)
        self.assertEqual(len(patches[1][1]), 2)
        self.assertEqual(molecular_patches(1, ())[0], (0, (0,), ()))
        model = LocalRBSGraphEncoder(4, excitations=4, max_configurations=100)
        with self.assertRaisesRegex(ValueError, "budget"):
            model._basis(5, torch.zeros(1, 5, 4))

    def test_infeasible_sector_retains_root_with_reported_fallback(self):
        graph = graph_for("[Na+].[Cl-]")
        model = GQCE(atom_hidden_feats=4, node_out_feats=8, local_qmp_excitations=4)
        statistics = model.graph_encoder.patch_statistics(graph, graph.edata["edge"])
        self.assertEqual(statistics["infeasible_roots"], 2)
        output = predict(model, graph)
        self.assertTrue(torch.isfinite(output).all())
        output.sum().backward()

    def test_masks_control_only_pooling_and_zero_mask_is_finite(self):
        graph = graph_for("CCO")
        features = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        pool = MaskedSumAndMean()
        mask = torch.tensor([[1.0], [0.0], [1.0]])
        pooled, returned = pool(graph, features, mask)
        summed = features[0] + features[2]
        torch.testing.assert_close(pooled, torch.cat((summed, summed / 2)).unsqueeze(0))
        torch.testing.assert_close(returned, mask)
        torch.testing.assert_close(
            pool(graph, features, torch.zeros_like(mask))[0], torch.zeros(1, 8)
        )

    def test_legacy_graph_and_model_rejection(self):
        graph = graph_for("CCCC")
        graph.edata["cqrw"] = torch.zeros(graph.num_edges(), 20)
        with self.assertRaisesRegex(ValueError, "Legacy"):
            predict(GQCE(atom_hidden_feats=4, node_out_feats=8), graph)
        with self.assertRaisesRegex(ValueError, "legacy"):
            build_model_from_run_args({"model_version": "fixed_excitation_replacement_v2"})
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "run_config.json").write_text(json.dumps({"format_version": 1}))
            with self.assertRaises(ValueError):
                load_run_config(directory)

    def test_train_checkpoint_reload_resume_and_prediction(self):
        import experiment_config
        import ppb_training as training

        smiles = ["CCCO", "CCNC", "CCOC", "CCCC", "CCOCC", "CCCNC"]
        graphs = [graph_for(s) for s in smiles]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data" / "graph_data"
            data.mkdir(parents=True)
            name = "fixture_" + GRAPH_DATA_TAG
            dgl.save_graphs(
                str(data / (name + ".bin")),
                graphs,
                {"labels": torch.tensor([0.1, 0.8, 0.3, 0.7, 0.2, 0.9])},
            )
            pd.DataFrame(
                {
                    "smiles": smiles,
                    "group": ["training"] * 2 + ["valid"] * 2 + ["test"] * 2,
                }
            ).to_csv(data / (name + "_group.csv"), index=False)
            with (
                patch.object(training, "PROJECT_ROOT", root),
                patch.object(experiment_config, "PROJECT_ROOT", root),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = training.train_classifier(
                        1,
                        "fixture",
                        class_weight="none",  # This tiny fixture contains only two grades.
                        num_epochs=2,
                        batch_size=2,
                        qmp_layers=1,
                        device="cpu",
                    )
                    resumed = training.train_classifier(
                        1,
                        "fixture",
                        class_weight="none",
                        num_epochs=2,
                        batch_size=2,
                        qmp_layers=1,
                        device="cpu",
                        resume=True,
                    )
                self.assertEqual(result["runs"], resumed["runs"])
                run_dir = Path(result["directories"]["model_dir"])
                payload = load_run_config(run_dir)
                model = build_model_from_run_args(payload["resolved_args"]).eval()
                checkpoint = torch.load(run_dir / (name + "_1_early_stop.pth"), map_location="cpu")
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                rows = pd.read_csv(
                    next(
                        Path(result["directories"]["prediction_dir"]).glob("*_test_prediction.csv")
                    )
                )
                with torch.no_grad():
                    values = predict(model, dgl.batch(graphs[4:])).numpy()
                np.testing.assert_allclose(values, rows[[f"prob_{i}" for i in range(4)]], atol=1e-7)
                counts = result["parameter_counts"]
                self.assertEqual(
                    counts["total"],
                    sum(v for key, v in counts.items() if key != "total"),
                )
                for key, value in (
                    ("local_qmp_excitations", 1),
                    ("message_passing_rounds", 1),
                    ("patch_radius", 2),
                    ("max_configurations", 256),
                ):
                    self.assertNotEqual(
                        build_run_id(dict(payload["resolved_args"], **{key: value})),
                        payload["run_id"],
                    )


if __name__ == "__main__":
    unittest.main()
