"""Prepare, inspect, run and summarize the PPB comparison/learning-curve suite."""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmark_data import (
    SPLITS,
    digest,
    file_digest,
    load_manifest,
    prepare_from_graphs,
    write_json,
)
from experiment_config import PROJECT_ROOT, ABLATION_VARIANTS
from model_schema import GRAPH_DATA_TAG
import training_defaults as defaults


HERE = Path(__file__).resolve().parent
METHODS = ("rf", "classical", "quantum", "dephased", "identity")


def selected_jobs(manifest, methods, fractions=None, skip_full_data_methods=(), seeds=None):
    if fractions is not None:
        available = {c["train_fraction"] for c in manifest["cases"]}
        if not set(fractions) <= available:
            raise ValueError("Requested fractions are absent from the manifest")
    jobs = []
    if seeds is not None and not set(seeds) <= {c["model_seed"] for c in manifest["cases"]}:
        raise ValueError("Requested seeds are absent from the manifest")
    for method in methods:
        for case in manifest["cases"]:
            if seeds is not None and case["model_seed"] not in seeds:
                continue
            if method in skip_full_data_methods and case["train_fraction"] == 1.0:
                continue
            if fractions is not None and case["train_fraction"] not in fractions:
                continue
            if method == "rf" and case["train_fraction"] != 1.0:
                continue
            jobs.append((method, case))
    if not jobs:
        raise ValueError("No matching jobs; RF is a full-data comparison only")
    return jobs


def implementation_hash():
    names = (
        "benchmark.py",
        "benchmark_data.py",
        "benchmark_baselines.py",
        "train_ppb.py",
        "ppb_training.py",
        "ppb_task.py",
        "prediction_head.py",
        "inference.py",
        "graph_utils.py",
        "experiment_config.py",
        "build_data.py",
        "gqce_model.py",
        "fixed_excitation.py",
        "local_quantum_encoder.py",
        "model_factory.py",
        "model_schema.py",
        "training_defaults.py",
    )
    return digest({name: file_digest(HERE / name) for name in names})


def run_settings(cli, method):
    if method == "rf":
        return dict(workers=cli.workers, rf_trees=cli.rf_trees)
    common = dict(
        epochs=cli.epochs,
        patience=cli.patience,
        batch_size=cli.batch_size,
        accelerator=cli.accelerator,
    )
    if method in ABLATION_VARIANTS:
        common.update(head_type=cli.head_type, class_weight=cli.class_weight)
        common.update(
            {
                key: getattr(cli, key, defaults.RECIPE_DEFAULTS[key])
                for key in defaults.RECIPE_KEYS
                if method != "classical"
                or key in ("head_hidden_feats", "head_dropout", "weight_decay")
            }
        )
        if method != "classical":
            common.update(
                excitations=cli.excitations,
                qmp_layers=cli.qmp_layers,
                fixed_schedule=cli.fixed_schedule,
                patch_batch_size=cli.patch_batch_size,
                min_patch_nodes=cli.min_patch_nodes,
                max_patch_nodes=cli.max_patch_nodes,
                patch_radius=cli.patch_radius,
                max_configurations=cli.max_configurations,
                coherence_readout=cli.coherence_readout,
            )
    return common


def preflight(python, method):
    imports = {
        "rf": "import numpy, sklearn, rdkit, joblib",
        "classical": "import torch, dgl, scipy, rdkit",
        "quantum": "import torch, dgl, scipy, rdkit",
        "dephased": "import torch, dgl, scipy, rdkit",
        "identity": "import torch, dgl, scipy, rdkit",
    }
    subprocess.run([python, "-c", imports[method]], check=True, timeout=60)


def run_suite(cli):
    manifest = load_manifest(cli.manifest)
    jobs = selected_jobs(
        manifest, cli.methods, cli.fractions, cli.skip_full_data_methods, cli.seeds
    )
    active_methods = list(dict.fromkeys(method for method, _ in jobs))
    settings = {method: run_settings(cli, method) for method in active_methods}
    interpreters = {method: sys.executable for method in active_methods}
    code_hash = implementation_hash()
    planned = []
    for method, case in jobs:
        identity = dict(
            method=method,
            manifest_id=manifest["manifest_id"],
            case=case,
            settings=settings[method],
            implementation=code_hash,
        )
        run_id = "{}-{}-{}".format(method, case["case_id"], digest(identity)[:12])
        directory = Path(cli.output).resolve() / run_id
        print(
            "[plan] {} | train={} val={} test={}{}".format(
                run_id,
                *(len(case["indices"][s]) for s in SPLITS),
                " | completed" if (directory / "result.json").exists() else "",
            ),
            flush=True,
        )
        planned.append((identity, directory, interpreters[method]))
    print(
        "[plan] {} runs; --execute starts training, otherwise no training is launched.".format(
            len(planned)
        )
    )
    if not cli.execute:
        return
    # Check ALL requested environments before starting a potentially long suite.
    for method in active_methods:
        preflight(interpreters[method], method)
    for identity, directory, python in planned:
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / "config.json"
        config = dict(identity=identity, manifest_path=str(Path(cli.manifest).resolve()))
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if previous["identity"] != identity:
                raise ValueError("Refusing to reuse a directory with a different identity")
        else:
            write_json(config_path, config)
        cmd = [
            python,
            str(Path(__file__).resolve()),
            "worker",
            "--config",
            str(config_path),
        ]
        if cli.resume:
            cmd += ["--resume"]
        log_path = directory / ("console-{}.log".format(time.time_ns()))
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                cmd,
                cwd=str(HERE),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                status = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
            if status:
                raise subprocess.CalledProcessError(status, cmd)
    collect_results(Path(cli.output), manifest["manifest_id"])


def worker(cli):
    from benchmark_baselines import run_rf, save_predictions

    config_path = Path(cli.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    identity = config["identity"]
    if identity["implementation"] != implementation_hash():
        raise ValueError("Code changed after planning; regenerate the experiment plan")
    manifest, case = load_manifest(config["manifest_path"], identity["case"]["case_id"])
    if manifest["manifest_id"] != identity["manifest_id"] or case != identity["case"]:
        raise ValueError("Manifest/case changed after planning")
    root = config_path.parent
    lock = root / "RUNNING.lock"
    # Exclusive lock: never silently run the same seed twice or overwrite its model.
    with lock.open("x", encoding="utf-8") as handle:
        handle.write("pid={}\n".format(os.getpid()))
    try:
        result_path = root / "result.json"
        if result_path.exists():
            saved = json.loads(result_path.read_text(encoding="utf-8"))
            if saved["identity"] != identity or saved["status"] != "complete":
                raise ValueError("Existing result identity/status mismatch")
            verify_prediction_files(saved)
            print("[skip] verified completed result: {}".format(root.name))
            return
        attempts = list(root.glob("attempt-*"))
        if attempts and not cli.resume:
            raise RuntimeError("Incomplete attempt exists; inspect logs and use --resume to retry")
        directory = root / "attempt-{:03d}".format(len(attempts) + 1)
        directory.mkdir()
        started = time.perf_counter()
        method, settings = identity["method"], identity["settings"]
        if settings.get("accelerator") == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        elif settings.get("accelerator") == "gpu":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("--accelerator gpu requested but CUDA is unavailable")
        if method in ABLATION_VARIANTS:
            from ppb_training import train_classifier

            quantum_keys = (
                "excitations",
                "qmp_layers",
                "fixed_schedule",
                "patch_batch_size",
                "min_patch_nodes",
                "max_patch_nodes",
                "patch_radius",
                "max_configurations",
                "coherence_readout",
            )
            quantum_settings = (
                {key: settings[key] for key in quantum_keys} if method != "classical" else {}
            )
            output = train_classifier(
                times=1,
                task_name=manifest["task_name"],
                split_type=manifest["split_type"],
                variant=method,
                num_epochs=settings["epochs"],
                patience=settings["patience"],
                batch_size=settings["batch_size"],
                head_type=settings["head_type"],
                class_weight=settings["class_weight"],
                **{key: settings[key] for key in defaults.RECIPE_KEYS if key in settings},
                **quantum_settings,
                device={"gpu": "cuda", "cpu": "cpu", "auto": "auto"}[settings["accelerator"]],
                resume=cli.resume,
                benchmark_manifest=config["manifest_path"],
                benchmark_case=case["case_id"],
                benchmark_execution_id=digest(identity),
            )
            run = output["runs"][0]
            # Re-read ordered checkpoint predictions so all methods use exactly
            # the same metric implementation and retain explicit source row IDs.
            pred_dir = Path(output["directories"]["prediction_dir"])
            predictions = {}
            for split, suffix in (
                ("training", "train"),
                ("valid", "val"),
                ("test", "test"),
            ):
                paths = list(pred_dir.glob("*_mol_1_{}_prediction.csv".format(suffix)))
                if len(paths) != 1:
                    raise RuntimeError("Missing/ambiguous QeRGCN predictions: {}".format(paths))
                with paths[0].open(newline="", encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle))
                expected = [manifest["rows"][i]["smiles"] for i in case["indices"][split]]
                if [r["smiles"] for r in rows] != expected:
                    raise ValueError("QeRGCN prediction order mismatch")
                predictions[split] = [[float(row[f"prob_{i}"]) for i in range(4)] for row in rows]
            output = dict(
                metrics=save_predictions(directory, manifest["rows"], case, predictions),
                best_epoch=run["best_epoch"],
                directories=output["directories"],
                parameter_counts=output["parameter_counts"],
                selection="validation_macro_f1",
            )
        else:
            output = run_rf(manifest, case, directory, settings)
        output.update(
            identity=identity,
            status="complete",
            attempt_dir=str(directory),
            elapsed_seconds=time.perf_counter() - started,
            python=sys.version,
        )
        output["prediction_sha256"] = {
            s: file_digest(directory / (s + "_predictions.csv")) for s in SPLITS
        }
        output["environment"] = {"python": sys.version.split()[0]}
        for name in (
            "numpy",
            "torch",
            "dgl",
            "rdkit",
            "sklearn",
            "chemprop",
            "transformers",
        ):
            module = sys.modules.get(name)
            if module is not None:
                output["environment"][name] = getattr(module, "__version__", "unknown")
        write_json(result_path, output)
        print("[complete] {}".format(root.name), flush=True)
    finally:
        lock.unlink()


def verify_prediction_files(result):
    for split, expected in result["prediction_sha256"].items():
        path = Path(result["attempt_dir"]) / (split + "_predictions.csv")
        if file_digest(path) != expected:
            raise ValueError("Prediction artifact was modified: {}".format(path))


def collect_results(root, manifest_id):
    groups, seed_rows = {}, []
    for path in sorted(Path(root).glob("*/result.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        identity = result["identity"]
        if result.get("status") != "complete" or identity["manifest_id"] != manifest_id:
            continue
        verify_prediction_files(result)
        case = identity["case"]
        # Different settings/code are NEVER pooled into one mean.
        protocol = digest(
            dict(
                settings=identity["settings"],
                code=identity["implementation"],
                environment=result.get("environment", {}),
            )
        )[:12]
        for split, metrics in result["metrics"].items():
            for metric, value in metrics.items():
                row = dict(
                    method=identity["method"],
                    train_fraction=case["train_fraction"],
                    model_seed=case["model_seed"],
                    subset_seed=case["subset_seed"],
                    protocol=protocol,
                    split=split,
                    metric=metric,
                    value=value,
                    elapsed_seconds=result["elapsed_seconds"],
                )
                seed_rows.append(row)
                key = (row["method"], row["train_fraction"], protocol, split, metric)
                groups.setdefault(key, []).append((case["model_seed"], value))
    if not seed_rows:
        print("[collect] No completed results for this manifest")
        return
    summary = []
    for key, pairs in sorted(groups.items()):
        if len({seed for seed, _ in pairs}) != len(pairs):
            raise ValueError("Duplicate seed results in summary group {}".format(key))
        values = [value for _, value in pairs if value is not None]
        summary.append(
            dict(
                zip(("method", "train_fraction", "protocol", "split", "metric"), key),
                n=len(values),
                mean=statistics.mean(values) if values else None,
                sample_sd=statistics.stdev(values) if len(values) > 1 else None,
            )
        )
    for name, rows in (("seed_metrics.csv", seed_rows), ("summary.csv", summary)):
        path = Path(root) / (manifest_id[:12] + "_" + name)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("[collect] {}".format(path))


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="action", required=True)
    prepare = sub.add_parser("prepare", help="Export the existing graph split; do not resplit")
    prepare.add_argument("--task-name", default="PPB_combined_cleaned")
    prepare.add_argument("--split-type", choices=["random", "scaffold"], default="random")
    prepare.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    prepare.add_argument("--seeds", type=int, nargs="+", default=[2022, 2032, 2042, 2052, 2062])
    prepare.add_argument(
        "--subset-seeds",
        type=int,
        nargs="+",
        default=[12022, 12032, 12042, 12052, 12062],
    )
    prepare.add_argument("--output", required=True)
    run = sub.add_parser("run", help="Print a plan; add --execute to train")
    run.add_argument("--manifest", required=True)
    run.add_argument(
        "--methods", nargs="+", choices=METHODS, default=["rf", "classical", "quantum"]
    )
    run.add_argument("--fractions", type=float, nargs="+")
    run.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Select model seeds already in the manifest",
    )
    run.add_argument(
        "--skip-full-data-methods",
        nargs="+",
        choices=tuple(ABLATION_VARIANTS),
        default=[],
        help="Omit existing 100%% runs from scheduling; does not import their metrics",
    )
    run.add_argument("--epochs", type=int, default=400)
    run.add_argument("--patience", type=int, default=20)
    run.add_argument("--batch-size", type=int, default=defaults.BATCH_SIZE)
    defaults.add_recipe_arguments(run, dashed=True)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--rf-trees", type=int, default=500)
    run.add_argument("--excitations", type=int, choices=[1, 2, 3, 4], default=defaults.EXCITATIONS)
    run.add_argument("--qmp-layers", type=int, default=defaults.CIRCUIT_LAYERS)
    run.add_argument("--fixed-schedule", action="store_true")
    run.add_argument("--patch-batch-size", type=int, default=defaults.PATCH_BATCH_SIZE)
    run.add_argument("--min-patch-nodes", type=int, default=6)
    run.add_argument("--max-patch-nodes", type=int, default=10)
    run.add_argument("--patch-radius", type=int, default=defaults.PATCH_RADIUS)
    run.add_argument("--max-configurations", type=int, default=defaults.MAX_CONFIGURATIONS)
    run.add_argument(
        "--no-coherence-readout",
        dest="coherence_readout",
        action="store_false",
        help="Disable coherent observables while retaining the matched readout shape",
    )
    run.add_argument("--accelerator", choices=["auto", "cpu", "gpu"], default="auto")
    run.add_argument(
        "--head-type",
        choices=["ordinal", "softmax", "regression_bins"],
        required=True,
        help="Explicitly choose the classification experiment; no automatic head selection",
    )
    run.add_argument(
        "--class-weight", choices=defaults.CLASS_WEIGHTS, default=defaults.CLASS_WEIGHT
    )
    run.add_argument("--output", default=str(PROJECT_ROOT / "result" / "benchmark_runs"))
    run.add_argument("--execute", action="store_true")
    run.add_argument("--resume", action="store_true")
    work = sub.add_parser("worker", help=argparse.SUPPRESS)
    work.add_argument("--config", required=True)
    work.add_argument("--resume", action="store_true")
    collect = sub.add_parser("collect")
    collect.add_argument("--manifest", required=True)
    collect.add_argument("--output", default=str(PROJECT_ROOT / "result" / "benchmark_runs"))
    return result


def main():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        try:
            if int(os.environ.get(name, "0")) < 1:
                raise ValueError
        except ValueError:
            os.environ[name] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    cli = parser().parse_args()
    if cli.action == "prepare":
        suffix = "_scaffold" if cli.split_type == "scaffold" else ""
        name = cli.task_name + "_" + GRAPH_DATA_TAG + suffix
        source = PROJECT_ROOT / "data" / "graph_data"
        for path in (source / (name + ".bin"), source / (name + "_group.csv")):
            if not path.is_file():
                raise FileNotFoundError(
                    "Run prepare on the training server; missing {}".format(path)
                )
        if Path(cli.output).exists():
            raise FileExistsError("Manifest exists; use it unchanged or choose a new path")
        manifest = prepare_from_graphs(
            source / (name + "_group.csv"),
            source / (name + ".bin"),
            task_name=cli.task_name,
            split_type=cli.split_type,
            fractions=cli.fractions,
            seeds=cli.seeds,
            subset_seeds=cli.subset_seeds,
        )
        write_json(cli.output, manifest)
        print("[manifest] {} | {} cases".format(cli.output, len(manifest["cases"])))
    elif cli.action == "run":
        if any(
            value < 1
            for value in (
                cli.epochs,
                cli.patience,
                cli.batch_size,
                cli.workers,
                cli.rf_trees,
            )
        ):
            raise ValueError("Epochs, patience, batch size, workers and RF trees must be positive")
        if len(set(cli.methods)) != len(cli.methods):
            raise ValueError("Duplicate methods requested")
        if not set(cli.skip_full_data_methods) <= set(cli.methods):
            raise ValueError("skip-full-data-methods must also be selected in methods")
        run_suite(cli)
    elif cli.action == "worker":
        worker(cli)
    else:
        collect_results(Path(cli.output), load_manifest(cli.manifest)["manifest_id"])


if __name__ == "__main__":
    main()
