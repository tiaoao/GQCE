"""Dependency-free protocol tests: python -m unittest discover -s gqce -p test_benchmark.py"""

import ast
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

from benchmark_data import (
    digest,
    indices_for,
    load_manifest,
    make_manifest,
    select_graph_sets,
    validate_rows,
    write_json,
)
from benchmark import (
    collect_results,
    selected_jobs,
    parser,
    implementation_hash,
    worker,
    run_settings,
)
from benchmark_baselines import save_predictions, rf_safe_features, rf_ready_matrix
from experiment_config import build_run_id, normalized_run_config
from train_ppb import build_parser
from ppb_task import classification_metrics, PROBABILITY_COLUMNS


def example():
    rows = [
        dict(
            row_id=i,
            smiles="C" * (i + 1),
            target=(i + 1) / 30,
            group="training" if i < 20 else "valid" if i < 24 else "test",
        )
        for i in range(28)
    ]
    return make_manifest(
        rows,
        "unit_fixture",
        "random",
        {},
        [0.25, 0.5, 0.75, 1.0],
        [2022, 2032],
        [12022, 12032],
    )


class Label:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class ProtocolTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is not installed")
    def test_rf_float64_finite_but_float32_overflow(self):
        import numpy as np

        source = np.array([[0, 1, -2.5, 1e300, -1e100, np.inf, np.nan]], dtype=np.float64)
        safe, invalid = rf_safe_features(source)
        self.assertEqual(invalid.tolist(), [[False, False, False, True, True, True, True]])
        self.assertTrue(np.isnan(safe[0, 3:]).all())
        self.assertEqual(source[0, 3], 1e300)  # No in-place mutation.
        with self.assertRaises(ValueError):
            rf_ready_matrix(source)
        with self.assertRaises(ValueError):
            rf_ready_matrix(safe)
        ready = rf_ready_matrix([[0, 1, -2.5, float(np.finfo(np.float32).max)]])
        self.assertEqual(ready.dtype, np.float32)
        self.assertTrue(np.isfinite(ready).all())

    def test_nested_fixed_holdouts(self):
        m = example()
        for seed in (2022, 2032):
            cases = [c for c in m["cases"] if c["model_seed"] == seed]
            for a, b in zip(cases, cases[1:]):
                self.assertLess(set(a["indices"]["training"]), set(b["indices"]["training"]))
                self.assertEqual(a["indices"]["valid"], b["indices"]["valid"])
                self.assertEqual(a["indices"]["test"], b["indices"]["test"])
        self.assertEqual(m["cases"][3]["indices"]["training"], list(range(20)))
        self.assertNotEqual(
            m["cases"][0]["indices"]["training"], m["cases"][4]["indices"]["training"]
        )

    def test_roundtrip_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            m = example()
            write_json(path, m)
            self.assertEqual(load_manifest(path), m)
            m["rows"][0]["target"] += 0.1
            write_json(path, m)
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_corrupt_subset_even_with_new_hash(self):
        m = example()
        m["cases"][0]["indices"]["training"][0] = 24
        m.pop("manifest_id")
        m["manifest_id"] = digest(m)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            write_json(path, m)
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_bad_fractions_targets_and_duplicates(self):
        rows = example()["rows"]
        for fraction in (0, -1, 1.1, float("nan"), 0.001):
            with self.assertRaises(ValueError):
                indices_for(rows, fraction, 12)
        for value in (-1, 2, float("nan")):
            bad = copy.deepcopy(rows)
            bad[0]["target"] = value
            with self.assertRaises(ValueError):
                validate_rows(bad)
        bad = copy.deepcopy(rows)
        bad[24]["smiles"] = bad[0]["smiles"]
        with self.assertRaises(ValueError):
            validate_rows(bad)

    def test_seed_validation(self):
        m = example()
        for seeds, sub_seeds in (([1, 1], [2, 3]), ([1], [2, 3]), ([-1], [2])):
            with self.assertRaises(ValueError):
                make_manifest(m["rows"], "x", "random", {}, [1], seeds, sub_seeds)

    def test_graph_selection_validates_unselected_rows(self):
        m = example()
        datasets = [
            [(r["smiles"], object(), Label(r["target"])) for r in m["rows"] if r["group"] == s]
            for s in ("training", "valid", "test")
        ]
        train, val, test = select_graph_sets(m, m["cases"][0], datasets)
        self.assertEqual([len(train), len(val), len(test)], [5, 4, 4])
        datasets[0][0] = ("wrong", object(), Label(0))
        with self.assertRaises(ValueError):
            select_graph_sets(m, m["cases"][0], datasets)

    def test_model_id_records_benchmark_identity(self):
        args = dict(
            task_name="x",
            ablation_variant="classical",
            loss_type="cumulative_bce",
            head_type="ordinal",
        )
        original = build_run_id(args)
        self.assertIsNone(normalized_run_config(args)["benchmark_identity"])
        self.assertEqual(original, build_run_id(dict(args, irrelevant_field="ignored")))
        self.assertNotEqual(original, build_run_id(dict(args, benchmark_identity={"case": "a"})))
        self.assertNotEqual(
            build_run_id(dict(args, benchmark_identity={"case": "a"})),
            build_run_id(dict(args, benchmark_identity={"case": "b"})),
        )

    def test_paired_jobs_no_extra_rf_learning_curve(self):
        m = example()
        jobs = selected_jobs(m, ["rf", "classical", "quantum", "dephased"])
        self.assertEqual(len(jobs), 26)
        self.assertEqual(len(selected_jobs(m, ["rf", "classical"], [1.0])), 4)
        self.assertEqual(
            len(
                selected_jobs(
                    m,
                    ["rf", "classical", "quantum"],
                    skip_full_data_methods=["classical", "quantum"],
                )
            ),
            14,
        )
        self.assertEqual(len(selected_jobs(m, ["quantum"], seeds=[2022])), 4)
        with self.assertRaises(ValueError):
            selected_jobs(m, ["quantum"], [0.1])

    def test_metrics_and_predictions(self):
        import numpy as np

        perfect = np.eye(4)
        self.assertEqual(classification_metrics([0, 1, 2, 3], perfect)["macro_f1"], 1)
        for targets, predictions in (
            ([0], perfect),
            ([0, 1, 2, 3], perfect * float("nan")),
        ):
            with self.assertRaises(ValueError):
                classification_metrics(targets, predictions)
        m, case = example(), example()["cases"][0]
        with tempfile.TemporaryDirectory() as temp:
            probabilities = {
                s: np.eye(4)[[m["rows"][i]["target_class"] for i in ids]]
                for s, ids in case["indices"].items()
            }
            metrics = save_predictions(temp, m["rows"], case, probabilities)
            self.assertTrue(all(v["accuracy"] == 1 for v in metrics.values()))
            with (Path(temp) / "training_predictions.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(r["row_id"]) for r in rows], case["indices"]["training"])

    def test_cli_default_does_not_train(self):
        cli = parser().parse_args(["run", "--manifest", "unused.json", "--head-type", "softmax"])
        self.assertFalse(cli.execute)
        self.assertFalse(cli.resume)
        cli = build_parser().parse_args(["--task_name", "x", "--head_type", "softmax"])
        self.assertEqual(cli.variant, "quantum")
        self.assertIsNone(cli.benchmark_manifest)
        self.assertEqual(len(implementation_hash()), 64)

    def test_rf_ignores_quantum_configuration(self):
        cli = parser().parse_args(["run", "--manifest", "unused.json", "--head-type", "softmax"])
        previous = run_settings(cli, "rf")
        cli.excitations = 4
        cli.epochs = 2
        self.assertEqual(previous, run_settings(cli, "rf"))

    def test_summary_uses_sample_sd(self):
        m = example()
        with tempfile.TemporaryDirectory() as temp:
            for i, value in enumerate([0.1, 0.2]):
                case = m["cases"][i * 4]
                identity = dict(
                    method="rf",
                    manifest_id=m["manifest_id"],
                    case=case,
                    settings={},
                    implementation="test",
                )
                write_json(
                    Path(temp) / str(i) / "result.json",
                    dict(
                        status="complete",
                        identity=identity,
                        metrics={"test": {"macro_f1": value}},
                        elapsed_seconds=1,
                    ),
                )
            with patch("benchmark.verify_prediction_files"):
                collect_results(Path(temp), m["manifest_id"])
            with next(Path(temp).glob("*_summary.csv")).open() as handle:
                row = next(csv.DictReader(handle))
            self.assertAlmostEqual(float(row["mean"]), 0.15)
            self.assertAlmostEqual(float(row["sample_sd"]), 0.07071067811865475)

    def test_modified_files_parse_on_this_python(self):
        for name in (
            "benchmark.py",
            "benchmark_data.py",
            "benchmark_baselines.py",
            "train_ppb.py",
            "experiment_config.py",
            "ppb_training.py",
            "prediction_head.py",
            "ppb_task.py",
        ):
            ast.parse((Path(__file__).parent / name).read_text(encoding="utf-8-sig"))

    def test_worker_graph_adapter_skip_and_integrity(self):
        m, case = example(), example()["cases"][0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest_path, config_path = (
                root / "manifest.json",
                root / "run" / "config.json",
            )
            write_json(manifest_path, m)
            identity = dict(
                method="classical",
                manifest_id=m["manifest_id"],
                case=case,
                implementation=implementation_hash(),
                settings=dict(
                    epochs=1,
                    patience=1,
                    batch_size=8,
                    excitations=2,
                    qmp_layers=2,
                    fixed_schedule=False,
                    patch_batch_size=16,
                    accelerator="auto",
                    min_patch_nodes=6,
                    max_patch_nodes=10,
                    patch_radius=3,
                    max_configurations=512,
                    coherence_readout=True,
                    head_type="ordinal",
                    class_weight="none",
                ),
            )
            write_json(config_path, dict(identity=identity, manifest_path=str(manifest_path)))
            pred_dir = root / "predictions"
            pred_dir.mkdir()

            def fake_train(**kwargs):
                self.assertEqual(kwargs["benchmark_execution_id"], digest(identity))
                for split, suffix in (
                    ("training", "train"),
                    ("valid", "val"),
                    ("test", "test"),
                ):
                    with (pred_dir / ("fixture_mol_1_" + suffix + "_prediction.csv")).open(
                        "w", newline=""
                    ) as handle:
                        writer = csv.writer(handle)
                        writer.writerow(["smiles", *PROBABILITY_COLUMNS])
                        writer.writerows(
                            [
                                m["rows"][i]["smiles"],
                                *[int(c == m["rows"][i]["target_class"]) for c in range(4)],
                            ]
                            for i in case["indices"][split]
                        )
                return dict(
                    runs=[dict(best_epoch=1)],
                    parameter_counts={"total": 1},
                    directories={"prediction_dir": str(pred_dir)},
                )

            module = types.SimpleNamespace(train_classifier=fake_train)
            cli = types.SimpleNamespace(config=str(config_path), resume=False)
            with patch.dict("sys.modules", {"ppb_training": module}):
                worker(cli)
                result = json.loads((config_path.parent / "result.json").read_text())
                self.assertEqual(result["metrics"]["test"]["accuracy"], 1)
                module.train_classifier = lambda **kw: self.fail("Completed run was retrained")
                worker(cli)
                damaged = Path(result["attempt_dir"]) / "test_predictions.csv"
                damaged.write_text("corrupt")
                with self.assertRaises(ValueError):
                    worker(cli)
            self.assertFalse((config_path.parent / "RUNNING.lock").exists())


if __name__ == "__main__":
    unittest.main()
