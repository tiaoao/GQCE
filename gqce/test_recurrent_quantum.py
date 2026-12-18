"""Synchronous graph-level recurrence, gradient paths and version contracts."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from train_ppb import build_parser
from build_data import build_molecular_graph
from experiment_config import build_run_id, load_run_config
from gqce_model import GQCE
from model_schema import MODEL_VERSION, GRAPH_DATA_TAG
from local_quantum_encoder import LocalRBSGraphEncoder
from model_factory import build_model_from_run_args
from ppb_training import build_optimizer, model_parameter_counts

torch.set_num_threads(1)


class RecurrentQuantumTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)

    @staticmethod
    def model(**kwargs):
        return (
            GQCE(
                atom_hidden_feats=8,
                node_out_feats=8,
                head_hidden_feats=8,
                bond_hidden_feats=4,
                local_qmp_dropout=0,
                head_dropout=0,
                **kwargs,
            )
            .double()
            .eval()
        )

    @staticmethod
    def graph(smiles="CCCO"):
        return build_molecular_graph(smiles, [])

    def test_rounds_share_one_encoder_and_receive_updated_synchronous_features(self):
        model = self.model()
        graph = self.graph()
        inputs, messages = [], []

        def record(module, args, output):
            inputs.append(args[1])
            messages.append(output)

        handle = model.graph_encoder.register_forward_hook(record)
        features = graph.ndata["node"].double()
        try:
            actual = model.encode_nodes(graph, features, graph.edata["edge"])
        finally:
            handle.remove()
        self.assertEqual(len(inputs), 2)
        self.assertEqual(sum(isinstance(m, LocalRBSGraphEncoder) for m in model.modules()), 1)
        initial = model.atom_encoder(features)
        torch.testing.assert_close(inputs[0], initial)
        first_update = model.node_updates[0](initial, messages[0])
        torch.testing.assert_close(inputs[1], first_update)
        torch.testing.assert_close(actual, model.node_updates[1](first_update, messages[1]))
        self.assertGreater((inputs[1] - inputs[0]).abs().max().item(), 1e-5)
        for update in model.node_updates:
            torch.testing.assert_close(update.gate_logit.sigmoid(), torch.tensor(0.5).double())
        # Inputs are read, never overwritten while another root is being encoded.
        torch.testing.assert_close(features, graph.ndata["node"].double())

    def test_second_round_reaches_environment_outside_original_root_patch(self):
        model = self.model(local_qmp_min_patch_nodes=2, local_qmp_max_patch_nodes=3, patch_radius=1)
        graph = self.graph("CCCC")
        features = graph.ndata["node"].double().clone().requires_grad_()
        weights = torch.arange(8, dtype=torch.float64)
        initial = model.atom_encoder(features)
        first = model.node_updates[0](
            initial, model.graph_encoder(graph, initial, graph.edata["edge"])
        )
        first_grad = torch.autograd.grad((first[0] * weights).sum(), features)[0]
        # Endpoint root 0 sees only atoms {0,1} in its original patch.
        torch.testing.assert_close(first_grad[2], torch.zeros(40).double(), atol=0, rtol=0)
        second = model.encode_nodes(graph, features, graph.edata["edge"])
        second_grad = torch.autograd.grad((second[0] * weights).sum(), features)[0]
        self.assertGreater(second_grad[2].abs().max().item(), 1e-7)
        # Two rounds still cannot see atom 3 under these radius-one patches.
        torch.testing.assert_close(second_grad[3], torch.zeros(40).double(), atol=0, rtol=0)

    def test_backpropagation_reaches_both_messages_gates_and_shared_schedule(self):
        model = self.model()
        graph = self.graph()
        messages = []

        def record(module, args, output):
            output.retain_grad()
            messages.append(output)

        handle = model.graph_encoder.register_forward_hook(record)
        try:
            nodes = model.encode_nodes(graph, graph.ndata["node"].double(), graph.edata["edge"])
            (nodes * torch.arange(8).double()).sum().backward()
        finally:
            handle.remove()
        self.assertEqual(len(messages), 2)
        for message in messages:
            self.assertIsNotNone(message.grad)
            self.assertTrue(torch.isfinite(message.grad).all())
            self.assertGreater(message.grad.abs().max().item(), 1e-8)
        for update in model.node_updates:
            self.assertGreater(update.gate_logit.grad.abs().item(), 1e-8)
        self.assertGreater(model.graph_encoder.circuit.schedule.grad.abs().max().item(), 1e-8)

    def test_patch_chunking_does_not_change_synchronous_result(self):
        graph = self.graph("CC(C)CO")
        narrow, wide = self.model(patch_batch_size=1), self.model(patch_batch_size=64)
        wide.load_state_dict(narrow.state_dict(), strict=True)
        with torch.no_grad():
            left = narrow.encode_nodes(graph, graph.ndata["node"].double(), graph.edata["edge"])
            right = wide.encode_nodes(graph, graph.ndata["node"].double(), graph.edata["edge"])
        torch.testing.assert_close(left, right, atol=1e-10, rtol=1e-10)

    def test_sharing_keeps_parameter_growth_to_gates_and_norms(self):
        once = GQCE(message_passing_rounds=1)
        twice = GQCE(message_passing_rounds=2)
        first, second = model_parameter_counts(once), model_parameter_counts(twice)
        self.assertEqual(first["local_qmp"], second["local_qmp"])
        self.assertEqual(second["node_updates"], 514)
        self.assertEqual(second["total"] - first["total"], 257)
        self.assertEqual(second["total"], 241308)
        optimizer = build_optimizer(twice, 0.001, 1e-4)
        decay = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
        for parameter in twice.node_updates.parameters():
            self.assertEqual(decay[id(parameter)], 0)

    def test_distinct_atom_hidden_and_state_widths_support_multiple_rounds(self):
        model = GQCE(atom_hidden_feats=5, node_out_feats=12, message_passing_rounds=3)
        self.assertEqual(model.atom_encoder[2].out_features, 12)
        self.assertEqual(model.graph_encoder.node_feats, 12)
        graph = self.graph()
        nodes = model.encode_nodes(graph, graph.ndata["node"], graph.edata["edge"])
        self.assertEqual(nodes.shape, (graph.num_nodes(), 12))
        nodes[:, 0].sum().backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        )

    def test_round_count_is_versioned_and_classical_identity_ignores_it(self):
        args = dict(
            model_version=MODEL_VERSION, ablation_variant="quantum", message_passing_rounds=2
        )
        self.assertNotEqual(build_run_id(args), build_run_id(dict(args, message_passing_rounds=1)))
        self.assertIn("-t2-", build_run_id(args))
        args["ablation_variant"] = "classical"
        self.assertEqual(build_run_id(args), build_run_id(dict(args, message_passing_rounds=1)))
        with self.assertRaisesRegex(ValueError, "legacy"):
            build_model_from_run_args(
                dict(model_version="local_rbs_ppb_classification_v5", graph_data_tag=GRAPH_DATA_TAG)
            )
        with tempfile.TemporaryDirectory() as directory:
            payload = dict(
                format_version=3,
                resolved_args=dict(model_version="local_rbs_ppb_classification_v5"),
            )
            (Path(directory) / "run_config.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Legacy"):
                load_run_config(directory)

    def test_cli_defaults_and_invalid_round_counts(self):
        cli = build_parser().parse_args(["--task_name", "fixture", "--head_type", "softmax"])
        self.assertEqual((cli.excitations, cli.qmp_layers, cli.message_passing_rounds), (3, 2, 2))
        for value in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                self.model(message_passing_rounds=value)


if __name__ == "__main__":
    unittest.main()
