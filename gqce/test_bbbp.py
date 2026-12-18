"""BBBP checks for task semantics, fixed splits and honest model selection."""

import csv
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from bbbp_task import BinaryPredictionHead, binary_metrics
from bbbp_data import load_datasets, prepare_dataset
from bbbp_training import fit_model, summarize, validate_training_manifest


torch.set_num_threads(1)


class BinaryTaskTests(unittest.TestCase):
    def test_positive_binary_labels_are_not_ppb_grade_three(self):
        head = BinaryPredictionHead(4)
        labels = torch.tensor([0, 1, 1, 0])
        logits = torch.tensor([[2., -1.], [-2., 3.], [0., 1.], [1., 0.]],
                              requires_grad=True)
        actual = head.loss(logits, labels)
        expected = F.cross_entropy(logits, labels)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad.abs().sum().item(), 0.)

    def test_head_exposes_two_normalized_class_probabilities(self):
        torch.manual_seed(2022)
        head = BinaryPredictionHead(4, projection_dropout=0.).eval()
        features = torch.randn(5, 4)
        logits = head(features, return_logits=True)
        probabilities = head(features)
        self.assertEqual(tuple(logits.shape), (5, 2))
        torch.testing.assert_close(probabilities, logits.softmax(-1))
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(5))

    def test_binary_class_weights_apply_to_the_correct_labels(self):
        head = BinaryPredictionHead(4)
        logits = torch.tensor([[1., 0.], [-1., 2.], [2., -2.]])
        labels = torch.tensor([0, 1, 1])
        weights = torch.tensor([1., 3.])
        actual = head.loss(logits, labels, weights)
        torch.testing.assert_close(actual, F.cross_entropy(logits, labels, weight=weights))

    def test_auroc_uses_probability_ranking_not_predicted_labels(self):
        labels = np.array([0, 1, 0, 1])
        good_positive = np.array([.6, .9, .7, .8])
        bad_positive = np.array([.9, .7, .8, .6])
        good = binary_metrics(labels, np.column_stack((1 - good_positive, good_positive)))
        bad = binary_metrics(labels, np.column_stack((1 - bad_positive, bad_positive)))
        # Every hard prediction is positive in both cases; only ranking differs.
        self.assertEqual(good["accuracy"], bad["accuracy"])
        self.assertAlmostEqual(good["roc_auc"], 1.)
        self.assertAlmostEqual(bad["roc_auc"], 0.)


class FixedDataTests(unittest.TestCase):
    def make_source(self, root):
        source = root / "input.csv"
        with source.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("smiles", "p_np"))
            for index in range(40):
                writer.writerow(("C" * (index + 2), index % 2))
            writer.writerow(("C(C)", 0))  # Same molecule/label as row 0.
            writer.writerow(("C(CCC)", 1))  # Conflicts with row 2 (CCCC, 0).
            writer.writerow(("this-is-not-smiles", 0))
        return source

    def test_fixed_split_round_trip_policies_and_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "分子图"
            root.mkdir()
            source = self.make_source(root)
            manifest_path = prepare_dataset(root, source, split_seed=2022)
            manifest, datasets = load_datasets(manifest_path)
            self.assertEqual(manifest["num_rows"], 42)
            self.assertEqual(sum(map(len, datasets.values())), 42)
            all_indices = [i for group in manifest["indices"].values() for i in group]
            self.assertEqual(sorted(all_indices), list(range(42)))
            for split, dataset in datasets.items():
                self.assertEqual(len(dataset), manifest["sample_counts"][split])
                self.assertEqual({int(row[2]) for row in dataset}, {0, 1})
                self.assertTrue(all(row[1].ndata["node"].shape[1] == 40 for row in dataset))
            # Changing the training RNG cannot regenerate the fixed data split.
            for seed in (2022, 2032, 2042):
                torch.manual_seed(seed)
                again, _ = load_datasets(manifest_path, splits=())
                self.assertEqual(again["manifest_id"], manifest["manifest_id"])
                self.assertEqual(again["indices"], manifest["indices"])
            again_path = prepare_dataset(root, source, split_seed=2022, cleaning="published")
            again, _ = load_datasets(again_path, splits=())
            self.assertEqual(again["manifest_id"], manifest["manifest_id"])
            self.assertGreater(manifest["cross_split_canonical_overlap_count"], 0)
            validate_training_manifest(manifest)
            # Deduplication remains an explicit alternative, never the default.
            clean_path = prepare_dataset(root, source, split_seed=2022, cleaning="deduplicated")
            clean, _ = load_datasets(clean_path, splits=())
            self.assertEqual(clean["num_rows"], 39)
            self.assertEqual(clean["cross_split_canonical_overlap_count"], 0)
            validate_training_manifest(clean)
            self.assertNotEqual(clean["manifest_id"], manifest["manifest_id"])
            # A modified cache must be rejected before it can change training data.
            rows = root / clean["artifacts"]["rows"]["relative"]
            with rows.open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                load_datasets(clean_path, splits=())


class TrainingSelectionTests(unittest.TestCase):
    def test_default_plateau_recipe_trains_at_the_final_learning_rate(self):
        from bbbp_experiments import parser, settings_from_args

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(()))
                self.local_qmp = SimpleNamespace(prepare_graph=lambda graph: None)

        datasets = {name: [["C", object(), label, -1, "C"] for label in (0, 1)]
                    for name in ("training", "valid")}
        settings = settings_from_args(parser().parse_args(["train", "--device", "cpu"]))
        learning_rates = []

        def training_step(model, loader, optimizer, *args):
            learning_rates.append(optimizer.param_groups[0]["lr"])
            return .5

        with tempfile.TemporaryDirectory() as temporary, \
                patch("bbbp_training.build_bbbp_model", side_effect=lambda settings: DummyModel()), \
                patch("bbbp_training.patch_coverage", return_value={}), \
                patch("bbbp_training.train_binary_epoch", side_effect=training_step), \
                patch("bbbp_training.evaluate_binary", return_value=dict(roc_auc=.7, macro_f1=.5, loss=.5)):
            _, report = fit_model(datasets, settings, temporary, {"test": "plateau"}, 2022)
        self.assertEqual(report["stop_reason"], "early_stopping")
        self.assertEqual(set(learning_rates), set(settings["learning_rates"]))
        self.assertEqual(learning_rates[-1], settings["learning_rates"][-1])

    def test_interrupted_resume_matches_continuous_training_and_committed_best(self):
        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(()))
                self.local_qmp = SimpleNamespace(prepare_graph=lambda graph: None)

        datasets = {name: [["C", object(), label, -1, "C"] for label in (0, 1)]
                    for name in ("training", "valid")}
        settings = dict(device="cpu", batch_size=2, class_weight="none",
                        learning_rates=[.001], weight_decay=0., epochs=4,
                        min_delta=.0001, lr_patience=5, patience=20)
        identity = {"test": "interrupted-resume"}

        def training_step(model, *args):
            # The update depends on RNG state, so a fresh seed on resume is wrong.
            with torch.no_grad():
                model.weight.add_(torch.rand(()))
            return float(model.weight)

        attempts = []

        def interrupt_third_update(model, *args):
            attempts.append(1)
            if len(attempts) == 3:
                raise InterruptedError("simulated interruption")
            return training_step(model, *args)

        with tempfile.TemporaryDirectory() as temporary, \
                patch("bbbp_training.build_bbbp_model", side_effect=lambda settings: DummyModel()), \
                patch("bbbp_training.patch_coverage", return_value={}), \
                patch("bbbp_training.evaluate_binary", return_value=dict(roc_auc=.7, macro_f1=.5, loss=.5)):
            uninterrupted = Path(temporary) / "continuous"
            interrupted = Path(temporary) / "resumed"
            with patch("bbbp_training.train_binary_epoch", side_effect=training_step):
                fit_model(datasets, settings, uninterrupted, identity, 2022)
            with patch("bbbp_training.train_binary_epoch", side_effect=interrupt_third_update):
                with self.assertRaises(InterruptedError):
                    fit_model(datasets, settings, interrupted, identity, 2022)
            # Simulate a best.pt written ahead of the last committed latest.pt.
            ahead = torch.load(interrupted / "best.pt", weights_only=False)
            ahead["model"]["weight"] = torch.tensor(999.)
            ahead["epoch"], ahead["validation_roc_auc"] = 3, .99
            torch.save(ahead, interrupted / "best.pt")
            with patch("bbbp_training.train_binary_epoch", side_effect=training_step):
                selected, report = fit_model(datasets, settings, interrupted, identity, 2022, resume=True)
            continuous_latest = torch.load(uninterrupted / "latest.pt", weights_only=False)
            resumed_latest = torch.load(interrupted / "latest.pt", weights_only=False)
            torch.testing.assert_close(continuous_latest["model"]["weight"], resumed_latest["model"]["weight"])
            torch.testing.assert_close(selected.weight, continuous_latest["best_checkpoint"]["model"]["weight"])
            self.assertEqual(report["best_epoch"], 1)
            self.assertEqual(report["validation_roc_auc"], .7)

    def test_validation_auroc_selects_checkpoint_and_completed_resume_reuses_it(self):
        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(()))
                self.local_qmp = SimpleNamespace(prepare_graph=lambda graph: None)

        model = DummyModel()
        datasets = {name: [["C", object(), label, -1, "C"] for label in (0, 1)]
                    for name in ("training", "valid")}
        settings = dict(device="cpu", batch_size=2, class_weight="sqrt_balanced",
                        learning_rates=[0.001], weight_decay=0., epochs=2,
                        min_delta=0.0001, lr_patience=10, patience=20)
        identity = {"task": "BBBP", "selection_metric": "roc_auc"}
        updates = []

        def training_step(current, *args):
            updates.append(len(updates) + 1)
            with torch.no_grad():
                current.weight.fill_(updates[-1])
            return 0.5

        # F1 improves while AUROC worsens: the first epoch must remain selected.
        scores = [dict(roc_auc=.9, macro_f1=.4, loss=.5),
                  dict(roc_auc=.8, macro_f1=.9, loss=.4)]
        with tempfile.TemporaryDirectory() as temporary, \
                patch("bbbp_training.build_bbbp_model", return_value=model), \
                patch("bbbp_training.patch_coverage", return_value={}), \
                patch("bbbp_training.train_binary_epoch", side_effect=training_step) as step, \
                patch("bbbp_training.evaluate_binary", side_effect=scores):
            selected, report = fit_model(datasets, settings, temporary, identity, 2022)
            self.assertEqual(report["best_epoch"], 1)
            self.assertEqual(report["validation_roc_auc"], .9)
            self.assertEqual(selected.weight.item(), 1.)
            self.assertEqual(step.call_count, 2)
            resumed, resumed_report = fit_model(datasets, settings, temporary, identity, 2022, resume=True)
            self.assertEqual(step.call_count, 2)
            self.assertEqual(resumed.weight.item(), 1.)
            self.assertEqual(resumed_report["best_epoch"], 1)

    def test_fitting_rejects_test_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "training and valid only"):
                fit_model({"training": [], "valid": [], "test": []}, {}, temporary, {}, 2022)

    def test_three_seed_summary_uses_sample_standard_deviation(self):
        results = []
        for seed, value in zip((2022, 2032, 2042), (.6, .7, .8)):
            identity = dict(manifest_id="fixed-data", settings={}, implementation_sha256="code",
                            runtime={}, split_seed=2022, model_seed=seed)
            results.append(dict(identity=identity, result_kind="formal", checkpoint="best.pt",
                                test={key: value for key in (
                                    "roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "macro_f1", "mcc")}))
        with tempfile.TemporaryDirectory() as temporary:
            summary = summarize(results, Path(temporary) / "summary.json")
            self.assertAlmostEqual(summary["test_metrics"]["roc_auc"]["mean"], .7)
            self.assertAlmostEqual(summary["test_metrics"]["roc_auc"]["std"], .1)
            self.assertEqual(summary["n_runs"], 3)
            with self.assertRaisesRegex(ValueError, "Duplicate training seeds"):
                summarize([results[0], results[0]], Path(temporary) / "bad.json")


if __name__ == "__main__":
    unittest.main()
