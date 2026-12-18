"""Resource-selection and exact pause/promotion regression tests."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from search_circuit import budget_score, multifidelity_search, search_lock

torch.set_num_threads(1)


class BudgetPolicyTests(unittest.TestCase):
    settings = dict(num_epochs=10, evaluate_test=False, lr_min_delta=0.0)

    def simulate(self, curve, **options):
        calls = []

        def run(k, layers, settings, budget):
            self.assertFalse(settings["evaluate_test"])
            calls.append((k, layers, budget))
            return dict(
                epoch=budget,
                complete=budget == settings["num_epochs"],
                history=[dict(epoch=e, macro_f1=curve(k, layers, e)) for e in range(1, budget + 1)],
            )

        with contextlib.redirect_stdout(io.StringIO()):
            trials, selected = multifidelity_search(
                self.settings, run, rungs=(2, 4, 6), rank_tolerance=0.001, **options
            )
        return calls, trials, selected

    def test_stable_pruning_saves_epochs_and_replay_does_not_train(self):
        def curve(k, layers, e):
            return 0.8 - abs(k - 2) * 0.1 - abs(layers - 3) * 0.02 + e * 0.001

        calls, trials, selected = self.simulate(curve)
        self.assertEqual(len(trials), 5)
        self.assertEqual((selected["k"], selected["layers"]), (2, 3))
        self.assertTrue(selected["complete"])
        self.assertLess(sum(row["epoch"] for row in trials), 50)
        self.assertEqual(sum(budget == 10 for _, _, budget in calls), 2)
        with contextlib.redirect_stdout(io.StringIO()):
            _, repeated = multifidelity_search(
                self.settings,
                lambda *args: self.fail("saved trial rerun"),
                completed=trials,
                rungs=(2, 4, 6),
                rank_tolerance=0.001,
            )
        self.assertEqual(selected["macro_f1"], repeated["macro_f1"])

    def test_changed_ranking_defers_pruning_for_late_improver(self):
        def curve(k, layers, epoch):
            if k == 3:
                return 0.4 if epoch <= 2 else 0.85
            return {1: 0.75, 2: 0.7}[k]

        calls, trials, selected = self.simulate(curve, stage="k")
        self.assertEqual(selected["k"], 3)
        self.assertIn((1, 2, 6), calls)
        self.assertIn((2, 2, 6), calls)
        for row in trials:
            event = next(e for e in row["screening"] if e["budget"] == 4)
            self.assertTrue(event["promoted"])
            self.assertEqual(event["reason"], "ranking_changed_defer_pruning")

    def test_close_candidates_all_finish_without_arbitrary_elimination(self):
        _, trials, _ = self.simulate(lambda k, layers, e: 0.7 + k * 0.0001, stage="k")
        self.assertTrue(all(row["complete"] for row in trials))

    def test_reused_l2_is_compared_using_only_matched_budget_history(self):
        def curve(k, layers, epoch):
            if layers == 2:
                return 0.5 + k * 0.01 if epoch <= 6 else 0.9 + k * 0.01
            return 0.8 if layers == 1 else 0.7

        _, trials, selected = self.simulate(curve)
        l2 = next(row for row in trials if (row["k"], row["layers"]) == (3, 2))
        event = next(e for e in l2["screening"] if e["stage"] == "depth" and e["budget"] == 4)
        self.assertEqual(event["macro_f1"], 0.53)
        self.assertFalse(event["promoted"])
        # Early history controls resource allocation; known terminal performance
        # still participates in final selection without requiring more training.
        self.assertEqual(selected["layers"], 2)
        self.assertAlmostEqual(selected["macro_f1"], 0.93)

    def test_boundary_extension_reuses_winning_extra_depth(self):
        def curve(k, layers, e):
            return 0.6 - abs(k - 2) * 0.1 + layers * 0.03

        _, trials, selected = self.simulate(curve, max_layers=4)
        self.assertEqual(selected["layers"], 4)
        with contextlib.redirect_stdout(io.StringIO()):
            _, selected = multifidelity_search(
                self.settings,
                lambda *args: self.fail("extra depth rerun"),
                completed=trials,
                rungs=(2, 4, 6),
                rank_tolerance=0.001,
                max_layers=4,
            )
        self.assertEqual(selected["layers"], 4)

    def test_budget_score_matches_checkpoint_minimum_delta(self):
        trial = dict(
            history=[
                dict(epoch=1, macro_f1=0.5),
                dict(epoch=2, macro_f1=0.50001),
                dict(epoch=3, macro_f1=0.8),
            ]
        )
        self.assertEqual(budget_score(trial, 2), dict(macro_f1=0.5, best_epoch=1))
        self.assertEqual(budget_score(trial, 3), dict(macro_f1=0.8, best_epoch=3))

    def test_invalid_budget_protocol_and_nonfinite_scores_are_rejected(self):
        for rungs in ((), (2, 2, 4), (4, 2), (0, 2)):
            with self.assertRaises(ValueError):
                multifidelity_search(self.settings, lambda *args: None, rungs=rungs)
        with self.assertRaises(ValueError):
            self.simulate(lambda *args: float("nan"))
        with self.assertRaises(ValueError):
            multifidelity_search(self.settings, lambda *args: None, rank_tolerance=-1)

    def test_search_lock_releases_ownership_after_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            lock = Path(directory) / "search.lock"
            with self.assertRaises(InterruptedError):
                with search_lock(lock):
                    with self.assertRaises(RuntimeError):
                        with search_lock(lock):
                            self.fail("concurrent lock acquired")
                    raise InterruptedError
            with search_lock(lock):
                pass


class BudgetTrainingTests(unittest.TestCase):
    @contextlib.contextmanager
    def training_root(self, root):
        import ppb_training
        import experiment_config

        with (
            patch.object(ppb_training, "PROJECT_ROOT", root),
            patch.object(experiment_config, "PROJECT_ROOT", root),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            yield ppb_training

    @staticmethod
    def latest(output):
        path = next(Path(output["directories"]["model_dir"]).glob("*_latest.pth"))
        return torch.load(path, map_location="cpu", weights_only=False)

    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_budget_promotions_exactly_match_continuous_quantum_training(self):
        from test_ppb_classification import fixture

        with tempfile.TemporaryDirectory() as directory:
            full_root, staged_root = Path(directory) / "full", Path(directory) / "staged"
            fixture(full_root)
            shutil.copytree(full_root / "data", staged_root / "data")
            recipe = dict(
                times=1,
                task_name="fixture",
                num_epochs=4,
                min_train_epochs=4,
                batch_size=2,
                device="cpu",
                evaluate_test=False,
                excitations=1,
                qmp_layers=2,
                atom_hidden_feats=8,
                node_out_feats=8,
                bond_hidden_feats=4,
                head_hidden_feats=8,
                local_qmp_dropout=0.2,
                head_dropout=0.2,
                lr_stage_patience=1,
                patience=1,
                lr_stages=[0.01, 0.001, 0.0001],
            )

            # Real stochastic quantum forward/backward; a controlled validation
            # sequence ensures the LR state actually changes across promotions.
            def flat_validation(*args, **kwargs):
                report = real_evaluation(*args, **kwargs)
                report["metrics"]["macro_f1"] = 0.5
                return report

            with self.training_root(full_root) as training:
                real_evaluation = training.evaluate_loader
                with patch.object(training, "evaluate_loader", side_effect=flat_validation):
                    full = training.train_classifier(**recipe)
            with self.training_root(staged_root) as training:
                with patch.object(training, "evaluate_loader", side_effect=flat_validation):
                    paused = training.train_classifier(**recipe, epoch_budget=1, resume="auto")
                    saved = self.latest(paused)
                    self.assertFalse(saved["complete"])
                    self.assertEqual(paused["runs"], [])
                    self.assertFalse(
                        list(Path(paused["directories"]["prediction_dir"]).glob("*.csv"))
                    )
                    with patch.object(
                        training, "train_epoch", side_effect=AssertionError("budget rerun")
                    ):
                        repeated = training.train_classifier(
                            **recipe, epoch_budget=1, resume="auto"
                        )
                    self.assertEqual(repeated["progress"], paused["progress"])
                    advanced = training.train_classifier(**recipe, epoch_budget=3, resume="auto")
                    self.assertEqual(advanced["directories"], paused["directories"])
                    self.assertEqual(self.latest(advanced)["stage"], 2)
                    self.assertFalse(self.latest(advanced)["complete"])
                    promoted = training.train_classifier(**recipe, epoch_budget=4, resume="auto")
            self.assertEqual(full["runs"], promoted["runs"])
            left, right = self.latest(full), self.latest(promoted)
            for key in (
                "model_state_dict",
                "optimizer_state_dict",
                "rng_state",
                "history",
                "best",
                "best_epoch",
                "stage",
                "waiting",
                "stop_reason",
            ):
                self.assert_nested_equal(left[key], right[key])
            self.assertEqual(right["epoch"], 4)
            self.assertTrue(right["complete"])
            self.assertFalse(list(Path(promoted["directories"]["prediction_dir"]).glob("*_test*")))

    def test_cli_multirung_search_and_restart_reuse(self):
        import search_circuit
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
                "4",
                "--rungs",
                "1",
                "2",
                "3",
                "--atom_hidden_feats",
                "8",
                "--node_out_feats",
                "8",
                "--bond_hidden_feats",
                "4",
                "--head_hidden_feats",
                "8",
                "--execute",
                "--output",
                str(root / "search"),
            ]
            with (
                self.training_root(root) as training,
                patch.object(search_circuit, "PROJECT_ROOT", root),
                patch("sys.argv", arguments),
            ):
                original_save = training.atomic_save

                def interrupt_after_checkpoint(value, path):
                    original_save(value, path)
                    if str(path).endswith("_latest.pth") and value["epoch"] == 2:
                        raise InterruptedError("checkpoint saved before search report update")

                with patch.object(training, "atomic_save", side_effect=interrupt_after_checkpoint):
                    with self.assertRaises(InterruptedError):
                        search_circuit.main()
                search_circuit.main()
                payload = json.loads(
                    next((root / "search").glob("search-*.json")).read_text(encoding="utf-8")
                )
                self.assertEqual(len(payload["trials"]), 5)
                self.assertTrue(payload["selected"]["complete"])
                self.assertTrue(all(len(row["screening"]) >= 2 for row in payload["trials"]))
                self.assertFalse(list((root / "prediction").rglob("*_test_prediction.csv")))
                with patch.object(
                    training,
                    "train_classifier",
                    side_effect=AssertionError("completed search rerun"),
                ):
                    search_circuit.main()

    def test_terminal_checkpoint_interruption_does_not_train_an_extra_epoch(self):
        from test_ppb_classification import fixture

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            recipe = dict(
                times=1,
                task_name="fixture",
                num_epochs=8,
                min_train_epochs=3,
                patience=1,
                staged_lr=False,
                variant="identity",
                batch_size=4,
                device="cpu",
                evaluate_test=False,
            )
            with self.training_root(root) as training:
                real_evaluation, original_save = training.evaluate_loader, training.atomic_save

                def flat_validation(*args, **kwargs):
                    result = real_evaluation(*args, **kwargs)
                    result["metrics"]["macro_f1"] = 0.5
                    return result

                def interrupt_before_export(value, path):
                    original_save(value, path)
                    if (
                        str(path).endswith("_latest.pth")
                        and value.get("stop_reason") == "early_stop"
                    ):
                        raise InterruptedError("terminal state saved before best-model export")

                with patch.object(training, "evaluate_loader", side_effect=flat_validation):
                    with patch.object(training, "atomic_save", side_effect=interrupt_before_export):
                        with self.assertRaises(InterruptedError):
                            training.train_classifier(**recipe, epoch_budget=3, resume="auto")
                    with patch.object(
                        training,
                        "train_epoch",
                        side_effect=AssertionError("extra epoch after early stop"),
                    ):
                        restored = training.train_classifier(
                            **recipe, epoch_budget=8, resume="auto"
                        )
                self.assertEqual(restored["progress"][0]["epoch"], 3)
                self.assertTrue(restored["progress"][0]["complete"])
                self.assertEqual(self.latest(restored)["stop_reason"], "early_stop")

    def test_budget_validation(self):
        from ppb_training import train_classifier

        for invalid in (0, -1, 5, 2.5):
            with self.assertRaises(ValueError):
                train_classifier(1, "unused", num_epochs=4, epoch_budget=invalid)
        with self.assertRaises(ValueError):
            train_classifier(2, "unused", num_epochs=4, epoch_budget=2)
        with self.assertRaises(ValueError):
            train_classifier(1, "unused", num_epochs=4, min_train_epochs=5)


if __name__ == "__main__":
    unittest.main()
