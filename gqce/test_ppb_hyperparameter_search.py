"""Tests of held-out search, immutable profiles, fixed assessment, and safe reuse."""

import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmark_data import file_digest, write_json
from ppb_experiments import parser
from ppb_hyperparameter_search import (
    BASELINES,
    compatible,
    evaluation_plan,
    freeze,
    grid,
    import_results,
    make_search,
    search,
)
from ppb_experiment_training import candidates_for, run_neural, run_tabular, save_phase_predictions
import test_ppb_experiments as fixtures


def setup_fixture(root):
    manifest = fixtures.fixture_manifest()
    path = root / "manifest.json"
    write_json(path, manifest)
    cli = parser().parse_args(
        ["hpo-search", "--manifest", str(path), "--output", str(root / "hpo"), "--device", "cpu"]
    )
    with patch("ppb_experiment_training.runtime_protocol", return_value={"fixture": True}):
        spec, base, search_manifest, plan = make_search(cli)
    out = Path(cli.output)
    write_json(out / "search_spec.json", spec)
    write_json(out / "manifests/base.json", base)
    write_json(out / "manifests/search.json", search_manifest)
    write_json(out / "search_plan.json", plan)
    return cli, base, search_manifest, plan


def finish_candidates(cli, manifest, plan):
    out = Path(cli.output)
    for job in plan["jobs"]:
        method = job["identity"]["method"]
        params = job["candidate_parameters"]
        preferred = (
            params == dict(min_samples_leaf=5, max_features=1.0)
            if method == "rf"
            else params == dict(num_leaves=63, min_child_samples=20)
            if method == "lightgbm"
            else params == dict(mpnn_depth=4, initial_lr=0.0005)
        )
        directory = out / "search/runs" / job["run_id"]
        directory.mkdir(parents=True)
        probabilities = np.eye(4) if preferred else np.full((4, 4), 0.25)
        metrics = save_phase_predictions(
            directory, manifest["rows"], job["identity"]["case"], {"valid": probabilities}, True
        )
        write_json(
            directory / "result.json",
            dict(
                identity=job["identity"],
                status="complete",
                metrics=metrics,
                directory=str(directory),
                prediction_sha256={"valid": file_digest(directory / "valid_predictions.csv")},
            ),
        )


class BaselineSearchTests(unittest.TestCase):
    def test_declared_space_includes_existing_settings_and_excludes_quantum(self):
        self.assertEqual(sum(len(grid(m)) for m in BASELINES), 36)
        for m in BASELINES:
            self.assertEqual(len(grid(m)), 6)
        self.assertIn(dict(mpnn_depth=2, initial_lr=0.001), grid("mpnn"))
        self.assertIn(dict(min_samples_leaf=3, max_features=0.33), grid("rf"))
        with self.assertRaises(ValueError):
            grid("gqce")

    def test_search_has_independent_seed_same_data_and_one_candidate_per_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            cli, base, manifest, plan = setup_fixture(Path(temp))
            self.assertEqual(len(plan["jobs"]), 36)
            self.assertEqual(manifest["cases"][0]["model_seed"], 9001)
            self.assertEqual(manifest["cases"][0]["indices"], base["cases"][0]["indices"])
            for job in plan["jobs"]:
                self.assertEqual(job["identity"]["phase"], "validation_search")
                self.assertFalse(job["identity"]["settings"]["tune"])
                self.assertEqual(
                    len(candidates_for(job["identity"]["method"], job["identity"]["settings"])), 1
                )
            cli.search_seed = 2022
            with self.assertRaises(ValueError):
                make_search(cli)

    def test_preview_never_creates_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "manifest.json"
            write_json(path, fixtures.fixture_manifest())
            cli = parser().parse_args(
                [
                    "hpo-search",
                    "--manifest",
                    str(path),
                    "--output",
                    str(root / "preview"),
                    "--device",
                    "cpu",
                ]
            )
            with (
                patch("ppb_experiment_training.runtime_protocol", return_value={}),
                redirect_stdout(io.StringIO()),
            ):
                search(cli)
            self.assertFalse((root / "preview").exists())

    def test_freeze_requires_all_candidates_and_selects_validation_winners(self):
        with tempfile.TemporaryDirectory() as temp:
            cli, base, manifest, plan = setup_fixture(Path(temp))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                freeze(cli)
            finish_candidates(cli, manifest, plan)
            with redirect_stdout(io.StringIO()):
                frozen = freeze(cli)
            self.assertEqual(
                frozen["profiles"]["mpnn"]["parameters"], dict(mpnn_depth=4, initial_lr=0.0005)
            )
            self.assertEqual(
                frozen["profiles"]["rf"]["parameters"], dict(min_samples_leaf=5, max_features=1.0)
            )
            self.assertEqual(
                frozen["profiles"]["lightgbm"]["parameters"],
                dict(num_leaves=63, min_child_samples=20),
            )
            with redirect_stdout(io.StringIO()):
                self.assertEqual(freeze(cli), frozen)

    def test_formal_plan_has_18_jobs_and_identical_settings_within_each_model(self):
        with tempfile.TemporaryDirectory() as temp:
            cli, base, manifest, plan = setup_fixture(Path(temp))
            finish_candidates(cli, manifest, plan)
            with redirect_stdout(io.StringIO()):
                freeze(cli)
            with patch("ppb_experiment_training.runtime_protocol", return_value={"fixture": True}):
                formal = evaluation_plan(Path(cli.output))
            self.assertEqual(len(formal["jobs"]), 18)
            for method in BASELINES:
                jobs = [j for j in formal["jobs"] if j["identity"]["method"] == method]
                self.assertEqual(
                    {j["identity"]["case"]["model_seed"] for j in jobs}, {2022, 2032, 2042}
                )
                self.assertTrue(
                    all(j["identity"]["settings"] == jobs[0]["identity"]["settings"] for j in jobs)
                )
                self.assertEqual(jobs[0]["identity"]["manifest_id"], base["manifest_id"])

    def test_modified_profile_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            cli, base, manifest, plan = setup_fixture(Path(temp))
            finish_candidates(cli, manifest, plan)
            with redirect_stdout(io.StringIO()):
                frozen = freeze(cli)
            frozen["profiles"]["mpnn"]["settings"]["mpnn_depth"] = 99
            write_json(Path(cli.output) / "frozen_configs.json", frozen)
            with self.assertRaisesRegex(ValueError, "Modified"):
                evaluation_plan(Path(cli.output))

    def test_neural_search_never_loads_or_exports_test_split(self):
        with tempfile.TemporaryDirectory() as temp:
            config = dict(fixtures.settings(), tune=False)
            data = fixtures.control_datasets()
            wanted = {k: data[k] for k in ("training", "valid")}
            with (
                patch("ppb_experiment_training.load_datasets", return_value=wanted) as load,
                redirect_stdout(io.StringIO()),
            ):
                result = run_neural(
                    "mpnn",
                    fixtures.fixture_manifest(),
                    fixtures.fixture_manifest()["cases"][0],
                    Path(temp),
                    config,
                    Path(temp),
                    False,
                    validation_only=True,
                )
            self.assertEqual(load.call_args.kwargs["splits"], ("training", "valid"))
            self.assertEqual(set(result["metrics"]), {"valid"})
            self.assertFalse(list(Path(temp).glob("test*")))

    def test_fixed_trees_train_exactly_one_requested_configuration(self):
        manifest = fixtures.fixture_manifest()
        matrix = np.arange(100, dtype=float).reshape(20, 5)
        for method, params in (
            ("rf", dict(min_samples_leaf=5, max_features=1.0)),
            ("lightgbm", dict(num_leaves=63, min_child_samples=20)),
        ):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temp:
                config = dict(fixtures.settings(), tabular_params=params, tune=False)
                with (
                    patch(
                        "ppb_experiment_training.molecular_features", return_value=(matrix, [], "fixture")
                    ),
                    redirect_stdout(io.StringIO()),
                ):
                    result = run_tabular(
                        method,
                        manifest,
                        manifest["cases"][0],
                        Path(temp),
                        config,
                        Path(temp),
                        validation_only=True,
                    )
                self.assertEqual(len(result["validation_trials"]), 1)
                for k, v in params.items():
                    self.assertEqual(result["selected_parameters"][k], v)
                self.assertEqual(set(result["metrics"]), {"valid"})
                self.assertFalse((Path(temp) / "test_predictions.csv").exists())

    def test_old_neural_schedule_and_other_settings_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as temp:
            cli, base, manifest, plan = setup_fixture(Path(temp))
            job = copy.deepcopy(next(j for j in plan["jobs"] if j["identity"]["method"] == "mpnn"))
            job["identity"]["phase"] = "fixed_evaluation"
            old = dict(
                identity=copy.deepcopy(job["identity"]),
                status="complete",
                selected={"settings": copy.deepcopy(job["identity"]["settings"])},
            )
            self.assertTrue(compatible(old, job))
            old["selected"]["settings"]["lr_patience"] = 10
            old["selected"]["settings"].pop("stopping_policy")
            self.assertFalse(compatible(old, job))
            old["selected"]["settings"] = copy.deepcopy(job["identity"]["settings"])
            old["identity"]["case"]["model_seed"] = 2022
            self.assertFalse(compatible(old, job))

    def test_search_prediction_export_rejects_test_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "validation predictions only"):
                save_phase_predictions(Path(temp), [], {}, dict(valid=[], test=[]), True)

    def test_tree_reuse_keeps_original_files_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cli, base, manifest, search_plan = setup_fixture(root)
            finish_candidates(cli, manifest, search_plan)
            with redirect_stdout(io.StringIO()):
                freeze(cli)
            with patch("ppb_experiment_training.runtime_protocol", return_value={"fixture": True}):
                plan = evaluation_plan(Path(cli.output))
            job = next(j for j in plan["jobs"] if j["identity"]["method"] == "rf")
            plan["jobs"] = [job]
            source = root / "old"
            result = fixtures.PPBExperimentTests().fake_result(source, base, job)
            result.update(
                status="complete",
                selected_parameters=dict(
                    job["identity"]["settings"]["tabular_params"], n_estimators=500
                ),
            )
            directory = source / "runs" / job["run_id"]
            (directory / "selected_model.joblib").write_bytes(b"test-fixture-only")
            write_json(directory / "result.json", result)
            before = file_digest(directory / "result.json")
            with redirect_stdout(io.StringIO()):
                import_results(plan, [source])
            target = Path(plan["output_root"]) / "runs" / job["run_id"]
            imported = json.loads((target / "result.json").read_text())
            self.assertEqual(imported["reuse_source"]["sha256"], before)
            self.assertEqual(file_digest(directory / "result.json"), before)
            self.assertTrue((target / "source_result.json").exists())
            import_results(plan, [source])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
