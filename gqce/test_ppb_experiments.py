"""Scientific and protocol checks for the PPB comparison suite."""

import copy
from contextlib import redirect_stdout
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import dgl
import numpy as np
import torch

from benchmark_data import file_digest, make_manifest, write_json
from benchmark_baselines import save_predictions
from build_data import build_molecular_graph
from ppb_experiments import claim_lock, collect_plan, make_plan, parser, process_exists, run, settings_from, verify_result
from ppb_baselines import DirectedMPNN, build_comparison_model, prepare_model_graph, reverse_edges
from ppb_experiment_training import fit_candidate, load_datasets

torch.set_num_threads(1)


def settings(smoke=True):
    return settings_from(parser().parse_args(["run", "--device", "cpu", "--threads", "1"]), smoke)


def fixture_manifest():
    rows = [dict(row_id=i, smiles="C" * (i + 1), target=[0.1, 0.7, 0.95, 0.999][i % 4],
                 group="training" if i < 12 else "valid" if i < 16 else "test") for i in range(20)]
    return make_manifest(rows, "fixture", "random", {}, [1.0],
                         [2022, 2032, 2042, 2052, 2062], [12022, 12032, 12042, 12052, 12062])


def control_datasets():
    return {
        split: [[smiles, build_molecular_graph(smiles, []), torch.tensor(target), -1, smiles]
                for smiles, target in zip(("CC", "CO", "CCO", "CCC"), (0.1, 0.7, 0.95, 0.999))]
        for split in ("training", "valid", "test")
    }


class PPBExperimentTests(unittest.TestCase):
    def test_plan_pairs_seeds_and_reuses_shared_gqce_jobs(self):
        manifest = fixture_manifest()
        original = copy.deepcopy(manifest)
        plan = make_plan(manifest, settings(False), "all", code="fixture")
        self.assertEqual(len(plan["jobs"]), 27)
        shared = [job for job in plan["jobs"] if job["identity"]["method"] == "gqce"
                  and job["identity"]["settings"]["qmp_layers"] == 2
                  and job["identity"]["settings"]["excitations"] == 3]
        self.assertEqual(len(shared), 3)
        for job in shared:
            self.assertEqual(job["groups"], ["main", "encoding"])
        self.assertTrue(all(j["identity"]["settings"]["excitations"] == 3 and
                            j["identity"]["settings"]["qmp_layers"] == 2 and
                            j["identity"]["settings"]["rounds"] == 2 for j in plan["jobs"]))
        self.assertEqual(manifest, original)

    def test_compact_parameters_are_single_seed_and_exports_keep_k_separate(self):
        manifest = fixture_manifest()
        plan = make_plan(manifest, settings(False), "parameters", code="fixture")
        quantum = [j for j in plan["jobs"] if j["identity"]["method"] == "gqce"]
        self.assertEqual(len(quantum), 3)
        self.assertEqual({(j["identity"]["settings"]["excitations"],
                           j["identity"]["settings"]["qmp_layers"],
                           j["identity"]["case"]["model_seed"]) for j in quantum},
                         {(3, 2, 2022), (2, 2, 2022), (3, 1, 2022)})
        first = make_plan(manifest, settings(False), "main", methods=["gqce"], seeds=[2022], code="fixture")
        self.assertIn(first["jobs"][0]["run_id"], {j["run_id"] for j in quantum})
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
            root = Path(temp)
            path = root / "manifest.json"
            write_json(path, manifest)
            plan.update(output_root=str(root), manifest_path=str(path))
            for job in plan["jobs"]:
                self.fake_result(root, manifest, job)
            pp = root / "plan.json"
            write_json(pp, plan)
            collect_plan(pp)
            summary = root / "summaries" / plan["plan_id"]
            for group, axis, values in (("excitation", "excitations", {"2", "3"}),
                                         ("depth", "depth", {"1", "2"})):
                with (summary / f"table_{group}.csv").open(encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual({r[axis] for r in rows}, values)
                self.assertTrue(all(r["split"] == "valid" and r["n"] == "1" and
                                    r["macro_f1_sd"] == "" for r in rows))
                self.assertTrue((summary / f"figure_{group}.png").exists())
            self.assertFalse((summary / "table_main.csv").exists())

    def test_unknown_seeds_and_invalid_depths_are_rejected(self):
        for kwargs in (dict(seeds=[8]), dict(layers=[0]), dict(layers=[1, 1])):
            with self.assertRaises(ValueError):
                make_plan(fixture_manifest(), settings(), "parameters", code="fixture", **kwargs)

    def test_runner_collects_its_own_plan_when_latest_pointer_changes(self):
        manifest = fixture_manifest()
        plan = make_plan(manifest, settings(), "main", methods=["rf"], seeds=[2022], code="test")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cli = parser().parse_args(["run", "--execute", "--device", "cpu", "--output", temp])
            process = MagicMock()
            process.__enter__.return_value = process
            process.stdout = []
            process.wait.return_value = 0

            def start_other_plan(*args, **kwargs):
                write_json(root / "latest_plan.json", {"plan_id": "a_different_plan"})
                return process

            with patch("ppb_experiments.load_manifest", return_value=manifest), \
                    patch("ppb_experiments.make_plan", return_value=plan), \
                    patch("ppb_experiments.preflight"), \
                    patch("ppb_experiment_training.runtime_protocol", return_value={}), \
                    patch("ppb_experiments.subprocess.Popen", side_effect=start_other_plan), \
                    patch("ppb_experiments.collect_plan") as collect, redirect_stdout(io.StringIO()):
                run(cli)
            collect.assert_called_once_with(root / "plans" / f"{plan['plan_id']}.json")

    def test_predictions_are_verified_at_actual_directory_after_project_move(self):
        manifest = fixture_manifest()
        plan = make_plan(manifest, settings(), "main", methods=["rf"], seeds=[2022], code="test")
        job = plan["jobs"][0]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = self.fake_result(root, manifest, job)
            actual = root / "runs" / job["run_id"]
            result["directory"] = str(root / "old_project_location")
            verify_result(result, manifest, job["identity"]["case"], directory=actual)
            prediction = actual / "test_predictions.csv"
            prediction.write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "Prediction file changed"):
                verify_result(result, manifest, job["identity"]["case"], directory=actual)

    def test_default_early_stopping_has_no_minimum_epoch_floor(self):
        config = dict(settings(False), width=16, local_hidden=16)
        self.assertEqual(config["min_epochs"], 0)
        self.assertEqual(config["epochs"], 400)
        self.assertEqual(config["lr_patience"], 5)
        self.assertEqual(config["patience"], 20)
        for invalid in (-1, 401):
            cli = parser().parse_args(["run", "--min-epochs", str(invalid)])
            with self.assertRaises(ValueError):
                settings_from(cli, False)
        for option in ("--patience", "--lr-patience"):
            with self.assertRaises(ValueError):
                settings_from(parser().parse_args(["run", option, "0"]), False)
        datasets = control_datasets()
        validation = {"loss": 1.0, "metrics": {"macro_f1": 0.5}}

        def changing_train(_args, model, *_rest):
            with torch.no_grad():
                next(model.parameters()).add_(1)
            return 1.0

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
            directory = Path(temp)
            output = io.StringIO()
            with patch("ppb_experiment_training.train_epoch", side_effect=changing_train) as train, \
                    patch("ppb_experiment_training.evaluate_loader", return_value=validation), \
                    redirect_stdout(output):
                model, selected = fit_candidate("mpnn", config, datasets, directory, 2022, False, "cpu")
            # First epoch improves; LR reductions at 6/11 cannot delay the stop at 21.
            self.assertEqual(train.call_count, 21)
            state = torch.load(directory / "latest.pt", weights_only=False)
            self.assertTrue(state["complete"])
            self.assertEqual((state["epoch"], state["stage"], state["early_stop_wait"]), (21, 2, 20))
            self.assertEqual(state["stop_reason"], "early_stop")
            self.assertEqual(selected["best_epoch"], 1)
            self.assertEqual(selected["final_epoch"], 21)
            self.assertEqual(selected["training_seconds"], sum(row["seconds"] for row in state["history"]))
            self.assertEqual(selected["validation_macro_f1"], 0.5)
            self.assertEqual([state["history"][i]["lr"] for i in (0, 6, 11)],
                             [0.001, 0.0005, 0.0001])
            best = torch.load(directory / "best.pt", weights_only=False)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, best["model"][key], atol=0, rtol=0)
            first_key = next(iter(model.state_dict()))
            self.assertFalse(torch.equal(state["model"][first_key], best["model"][first_key]))
            self.assertIn("early_stop_wait=20/20", output.getvalue())
            self.assertIn("stop=early_stop epoch=21 best_epoch=1", output.getvalue())
            with patch("ppb_experiment_training.train_epoch") as resumed_train:
                _, resumed = fit_candidate("mpnn", config, datasets, directory, 2022, True, "cpu")
            resumed_train.assert_not_called()
            self.assertEqual(resumed["best_epoch"], 1)
            self.assertEqual(resumed["training_seconds"], selected["training_seconds"])

    def test_improvement_resets_both_counters_without_restarting_lr_schedule(self):
        config = dict(settings(False), width=16, local_hidden=16)
        scores = [0.5] * 5 + [0.6] * 6 + [0.7] * 21
        scores[2] = 0.50005  # Below min_delta: this must not reset either counter.
        validations = [{"loss": 1.0, "metrics": {"macro_f1": score}} for score in scores]
        with tempfile.TemporaryDirectory() as temp:
            with patch("ppb_experiment_training.train_epoch", return_value=1.0) as train, \
                    patch("ppb_experiment_training.evaluate_loader", side_effect=validations), \
                    redirect_stdout(io.StringIO()):
                _, selected = fit_candidate("mpnn", config, control_datasets(), Path(temp),
                                             2022, False, "cpu")
            state = torch.load(Path(temp) / "latest.pt", weights_only=False)
        self.assertEqual(train.call_count, 32)
        self.assertEqual(selected["best_epoch"], 12)
        history = {row["epoch"]: row for row in state["history"]}
        for epoch in (6, 12):
            self.assertEqual((history[epoch]["early_stop_wait"], history[epoch]["lr_wait"]), (0, 0))
        self.assertEqual(history[3]["early_stop_wait"], 2)
        self.assertEqual(history[6]["next_lr"], 0.001)
        self.assertEqual(history[11]["next_lr"], 0.0005)
        self.assertEqual(history[12]["next_lr"], 0.0005)
        self.assertEqual(history[17]["next_lr"], 0.0001)
        self.assertEqual(history[32]["early_stop_wait"], 20)

    def test_resume_preserves_both_plateau_counters_and_stopping_epoch(self):
        config = dict(settings(False), width=16, local_hidden=16)
        datasets = control_datasets()
        validation = {"loss": 1.0, "metrics": {"macro_f1": 0.5}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch("ppb_experiment_training.train_epoch", return_value=1.0), \
                    patch("ppb_experiment_training.evaluate_loader", return_value=validation), \
                    redirect_stdout(io.StringIO()):
                fit_candidate("mpnn", config, datasets, root / "full", 2022, False, "cpu")
            with patch("ppb_experiment_training.train_epoch", side_effect=[1.0] * 7 + [RuntimeError("interrupt")]), \
                    patch("ppb_experiment_training.evaluate_loader", return_value=validation), \
                    redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "interrupt"):
                    fit_candidate("mpnn", config, datasets, root / "resume", 2022, False, "cpu")
            paused = torch.load(root / "resume/latest.pt", weights_only=False)
            self.assertEqual((paused["epoch"], paused["stage"], paused["early_stop_wait"],
                              paused["lr_wait"]), (7, 1, 6, 1))
            with patch("ppb_experiment_training.train_epoch", return_value=1.0) as train, \
                    patch("ppb_experiment_training.evaluate_loader", return_value=validation), \
                    redirect_stdout(io.StringIO()):
                _, selected = fit_candidate("mpnn", config, datasets, root / "resume", 2022, True, "cpu")
            self.assertEqual(train.call_count, 14)
            full = torch.load(root / "full/latest.pt", weights_only=False)
            resumed = torch.load(root / "resume/latest.pt", weights_only=False)
            self.assertEqual(selected["training_seconds"], sum(row["seconds"] for row in resumed["history"]))
        for key in ("epoch", "stage", "early_stop_wait", "lr_wait", "stop_reason", "complete"):
            self.assertEqual(full[key], resumed[key])
        for left, right in zip(full["history"], resumed["history"]):
            self.assertEqual({k: v for k, v in left.items() if k != "seconds"},
                             {k: v for k, v in right.items() if k != "seconds"})

    def test_legacy_counter_checkpoint_is_not_silently_reinterpreted(self):
        config = dict(settings(), epochs=1)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch("ppb_experiment_training.train_epoch", return_value=1.0), \
                    patch("ppb_experiment_training.evaluate_loader",
                          return_value={"loss": 1.0, "metrics": {"macro_f1": 0.5}}), \
                    redirect_stdout(io.StringIO()):
                fit_candidate("mpnn", config, control_datasets(), directory, 2022, False, "cpu")
            state = torch.load(directory / "latest.pt", weights_only=False)
            state.pop("stopping_policy")
            torch.save(state, directory / "latest.pt")
            with patch("ppb_experiment_training.train_epoch") as train:
                with self.assertRaisesRegex(ValueError, "explicit protocol migration"):
                    fit_candidate("mpnn", config, control_datasets(), directory, 2022, True, "cpu")
            train.assert_not_called()

    def test_resume_reclaims_only_exited_process_locks(self):
        self.assertTrue(process_exists(os.getpid()))
        self.assertFalse(process_exists(0))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
            lock = Path(temp) / "RUNNING.lock"
            lock.write_text("987654321")
            with patch("ppb_experiments.process_exists", return_value=False):
                claim_lock(lock, True)
            self.assertEqual(lock.read_text(), str(os.getpid()))
            with self.assertRaises(RuntimeError):
                claim_lock(lock, True)

    def test_directed_messages_exclude_reverse_edges(self):
        graph = dgl.graph(([0, 1, 1, 2], [1, 0, 2, 1]))
        state = torch.tensor([[10.], [20.], [30.], [40.]])
        torch.testing.assert_close(DirectedMPNN.aggregate(graph, state),
                                   torch.tensor([[0.], [40.], [10.], [0.]]))
        torch.testing.assert_close(reverse_edges(graph), torch.tensor([1, 0, 3, 2]))
        invalid = dgl.graph(([0], [1]), num_nodes=2)
        with self.assertRaises(ValueError):
            reverse_edges(invalid)

    @staticmethod
    def forward(model, graph, logits=False):
        prepare_model_graph(model, graph)
        return model(graph, graph.ndata["node"].float(), graph.edata["edge"].long(),
                     graph.ndata["smask"].float().unsqueeze(-1),
                     return_raw_prediction=logits)[0]

    def test_gqce_model_have_finite_gradients_and_four_class_probabilities(self):
        for method in ("mpnn", "dmpnn", "attentivefp", "ngnn", "local_mpnn", "gqce", "identity"):
            with self.subTest(method=method):
                model = build_comparison_model(method, settings())
                graph = build_molecular_graph("CCO", [])
                logits = self.forward(model, graph, True)
                model.classical_head.loss(logits, torch.tensor([0.95])).backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                self.assertTrue(grads)
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(any(g.abs().max() > 0 for g in grads))
                model.eval()
                probability = self.forward(model, graph)
                self.assertEqual(tuple(probability.shape), (1, 4))
                torch.testing.assert_close(probability.sum(-1), torch.ones(1))

    def test_atom_and_edge_reordering_preserve_prediction(self):
        graph = build_molecular_graph("CC(C)O", [])
        reordered = dgl.reorder_graph(graph, node_permute_algo="custom",
                                      permute_config={"nodes_perm": [3, 1, 0, 2]},
                                      edge_permute_algo="src")
        for method in ("mpnn", "dmpnn", "attentivefp", "ngnn", "local_mpnn", "gqce"):
            with self.subTest(method=method):
                model = build_comparison_model(method, settings()).eval()
                with torch.no_grad():
                    torch.testing.assert_close(self.forward(model, graph), self.forward(model, reordered),
                                               atol=2e-5, rtol=2e-5)

    def test_batching_other_molecules_does_not_change_a_molecular_prediction(self):
        for method in ("mpnn", "dmpnn", "attentivefp", "ngnn", "local_mpnn", "gqce", "identity"):
            with self.subTest(method=method):
                model = build_comparison_model(method, settings()).eval()
                graphs = [build_molecular_graph(s, []) for s in ("CCO", "c1ccncc1", "CC(=O)N")]
                with torch.no_grad():
                    separate = torch.cat([self.forward(model, graph) for graph in graphs])
                    batched = self.forward(model, dgl.batch(graphs))
                torch.testing.assert_close(separate, batched, atol=2e-5, rtol=2e-5)

    def test_isolated_and_disconnected_molecules_are_supported(self):
        for method in ("mpnn", "dmpnn", "attentivefp", "ngnn", "local_mpnn", "gqce", "identity"):
            model = build_comparison_model(method, settings()).eval()
            for smiles in ("[Na+]", "C.C"):
                with self.subTest(method=method, smiles=smiles), torch.no_grad():
                    out = self.forward(model, build_molecular_graph(smiles, []))
                    self.assertTrue(torch.isfinite(out).all())

    def test_local_control_matches_patch_selector_and_outer_architecture(self):
        config = settings(False)
        quantum = build_comparison_model("gqce", config)
        control = build_comparison_model("local_mpnn", config)
        graph = build_molecular_graph("CC(C)CCCO", [])
        q, c = quantum.local_qmp.prepare_graph(graph), control.local_qmp.prepare_graph(graph)
        self.assertEqual(set(q), set(c))
        for size in q:
            for left, right in zip(q[size], c[size]):
                torch.testing.assert_close(left, right)
        self.assertEqual(quantum.atom_encoder.state_dict().keys(), control.atom_encoder.state_dict().keys())
        self.assertEqual(len(quantum.node_updates), len(control.node_updates))
        counts = [sum(p.numel() for p in m.parameters()) for m in (quantum, control)]
        self.assertLess(abs(counts[0] - counts[1]) / counts[0], 0.02)

    def test_resume_restores_optimizer_and_random_state(self):
        config = dict(settings(), epochs=2)
        datasets = {}
        for split in ("training", "valid", "test"):
            datasets[split] = [[smiles, build_molecular_graph(smiles, []), torch.tensor(target), -1, smiles]
                               for smiles, target in zip(("CC", "CO", "CCO", "CCC"),
                                                          (0.1, 0.7, 0.95, 0.999))]
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
            root = Path(temp)
            full, _ = fit_candidate("mpnn", config, datasets, root / "full", 2022, False, "cpu")
            from ppb_experiment_training import train_epoch as real_train
            calls = 0

            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("simulated interruption")
                return real_train(*args, **kwargs)

            with patch("ppb_experiment_training.train_epoch", interrupted):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    fit_candidate("mpnn", config, datasets, root / "resume", 2022, False, "cpu")
            resumed, _ = fit_candidate("mpnn", config, datasets, root / "resume", 2022, True, "cpu")
            for key, value in full.state_dict().items():
                torch.testing.assert_close(value, resumed.state_dict()[key], atol=0, rtol=0)
            uninterrupted = torch.load(root / "full/latest.pt", weights_only=False)
            continued = torch.load(root / "resume/latest.pt", weights_only=False)
            for key, value in uninterrupted["model"].items():
                torch.testing.assert_close(value, continued["model"][key], atol=0, rtol=0)
            for key, state in uninterrupted["optimizer"]["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(value, continued["optimizer"]["state"][key][name],
                                               atol=0, rtol=0)

    def test_source_row_alignment_and_windows_relative_paths(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
            root = Path(temp)
            (root / "data").mkdir()
            graph_file, group_file = root / "data/graphs.bin", root / "data/groups.csv"
            graph_file.write_bytes(b"mock graphs, validated by source hash")
            manifest = fixture_manifest()
            rows = manifest["rows"]
            with group_file.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["smiles", "group"])
                writer.writeheader()
                writer.writerows({k: row[k] for k in ("smiles", "group")} for row in rows)
            manifest["sources"] = dict(graph_relative="data\\graphs.bin", group_relative="data\\groups.csv",
                                        bin_sha256=file_digest(graph_file), group_sha256=file_digest(group_file))
            graphs = [build_molecular_graph(row["smiles"], []) for row in rows]
            info = dict(labels=torch.tensor([row["target"] for row in rows]))
            case = manifest["cases"][0]
            with patch("dgl.data.utils.load_graphs", return_value=(graphs, info)):
                loaded = load_datasets(manifest, case, root)
                self.assertEqual(len(loaded["test"]), 4)
                rows[0]["smiles"] = "N"
                with self.assertRaisesRegex(ValueError, "alignment"):
                    load_datasets(manifest, case, root)

    @staticmethod
    def fake_result(root, manifest, job):
        directory = root / "runs" / job["run_id"]
        directory.mkdir(parents=True)
        case = job["identity"]["case"]
        probabilities = {split: np.full((len(case["indices"][split]), 4), 0.25)
                         for split in ("training", "valid", "test")}
        result = dict(identity=job["identity"], directory=str(directory), status="complete",
                       elapsed_seconds=0.1,
                       metrics=save_predictions(directory, manifest["rows"], case, probabilities),
                       prediction_sha256={split: file_digest(directory / f"{split}_predictions.csv")
                                          for split in probabilities})
        write_json(directory / "result.json", result)
        return result

    def test_exported_labels_are_checked_even_with_recomputed_file_hash(self):
        manifest = fixture_manifest()
        plan = make_plan(manifest, settings(), "main", methods=["rf"], seeds=[2022], code="test")
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
            result = self.fake_result(Path(temp), manifest, plan["jobs"][0])
            case = plan["jobs"][0]["identity"]["case"]
            verify_result(result, manifest, case)
            path = Path(result["directory"]) / "test_predictions.csv"
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["label"] = str((int(rows[0]["label"]) + 1) % 4)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            result["prediction_sha256"]["test"] = file_digest(path)
            with self.assertRaisesRegex(ValueError, "labels"):
                verify_result(result, manifest, case)

    def test_summaries_are_isolated_by_plan_and_do_not_pool_runtime_environments(self):
        manifest = fixture_manifest()
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as temp:
            root = Path(temp)
            manifest_path = root / "manifest.json"
            write_json(manifest_path, manifest)
            first = make_plan(manifest, settings(), "main", methods=["rf"], seeds=[2022], code="test")
            second = make_plan(manifest, settings(), "encoding", methods=["identity"], seeds=[2022], code="test")
            for plan in (first, second):
                plan.update(output_root=str(root), manifest_path=str(manifest_path))
                self.fake_result(root, manifest, plan["jobs"][0])
                path = root / f"{plan['plan_id']}.json"
                write_json(path, plan)
                with patch("ppb_experiments.plot_summaries"):
                    collect_plan(path)
            self.assertTrue((root / "summaries" / first["plan_id"] / "table_main.csv").exists())
            self.assertFalse((root / "summaries" / second["plan_id"] / "table_main.csv").exists())
            self.assertEqual(json.loads((root / "latest_summary.json").read_text())["plan_id"], second["plan_id"])
            mixed = make_plan(manifest, settings(), "main", methods=["rf"], seeds=[2022, 2032],
                              code="mixed", environment={"effective_device": "cpu"})
            mixed["jobs"][1]["identity"]["runtime"] = {"effective_device": "cuda"}
            mixed.update(output_root=str(root), manifest_path=str(manifest_path))
            for job in mixed["jobs"]:
                self.fake_result(root, manifest, job)
            path = root / "mixed.json"
            write_json(path, mixed)
            with self.assertRaisesRegex(ValueError, "Mixed"):
                collect_plan(path)


if __name__ == "__main__":
    unittest.main()
