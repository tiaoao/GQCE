"""Reproducible PPB main, encoding and depth experiments on PPB data."""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmark_data import (SPLITS, digest, file_digest, load_manifest, make_manifest,
                            prepare_from_graphs, write_json)
from experiment_config import PROJECT_ROOT
import training_defaults as defaults

MAIN = ("rf", "lightgbm", "mpnn", "attentivefp", "dmpnn", "ngnn", "gqce")
ENCODING = ("gqce", "local_mpnn", "identity")
DEFAULT_SEEDS = (2022, 2032, 2042)
PARAMETER_SEED = 2022
METHODS = tuple(dict.fromkeys(MAIN + ENCODING + ("rgcn", "dephased")))
HERE = Path(__file__).resolve().parent


def prepare(cli):
    graph = PROJECT_ROOT / "data/graph_data/PPB_combined_cleaned_bonds_v2.bin"
    group = PROJECT_ROOT / "data/graph_data/PPB_combined_cleaned_bonds_v2_group.csv"
    payload = prepare_from_graphs(group, graph, task_name="PPB_combined_cleaned",
                                  split_type="random", fractions=[1.0],
                                  seeds=cli.seeds, subset_seeds=[s + 10000 for s in cli.seeds])
    sources = dict(payload["sources"], graph_relative=graph.relative_to(PROJECT_ROOT).as_posix(),
                   group_relative=group.relative_to(PROJECT_ROOT).as_posix(), smoke=cli.smoke)
    rows = payload["rows"]
    if cli.smoke:
        from dgl.data.utils import load_graphs
        graphs, _ = load_graphs(str(graph))
        selected = []
        for split in SPLITS:
            for grade in range(4):
                candidates = [r for r in rows if r["group"] == split and r["target_class"] == grade]
                candidates.sort(key=lambda r: (graphs[r["row_id"]].num_nodes(), r["row_id"]))
                selected += candidates[:8 if split == "training" else 4]
        rows = [dict(row, row_id=i, source_row_id=row["row_id"])
                for i, row in enumerate(selected)]
    payload = make_manifest(rows, payload["task_name"], "random", sources, [1.0], cli.seeds,
                            [s + 10000 for s in cli.seeds])
    output = Path(cli.output or PROJECT_ROOT / "data" /
                  ("ppb_experiments_smoke.json" if cli.smoke else "ppb_experiments.json"))
    if output.exists():
        old = load_manifest(output)
        if old["manifest_id"] != payload["manifest_id"]:
            raise ValueError(f"Manifest already differs; choose a new --output: {output}")
    write_json(output, payload)
    print(f"[prepare] {output} | {len(rows)} molecules | seeds={cli.seeds} | smoke={cli.smoke}")


def implementation_hash():
    # Tests/docs do not affect identity. Core training/graph/label implementations do.
    return digest({p.name: file_digest(p) for p in sorted(HERE.glob("*.py"))
                   if not p.name.startswith("test_")})


def settings_from(cli, smoke):
    settings = dict(epochs=cli.epochs, min_epochs=cli.min_epochs, patience=cli.patience,
                    batch_size=cli.batch_size, device=cli.device, threads=cli.threads,
                    lr_stages=list(defaults.LR_STAGES), lr_patience=cli.lr_patience, min_delta=1e-4,
                    stopping_policy="independent_plateau_v1",
                    class_weight=defaults.CLASS_WEIGHT, weight_decay=defaults.WEIGHT_DECAY,
                    width=128, mpnn_depth=3, local_hidden=cli.local_hidden,
                    ngnn_radius=2, excitations=cli.excitations, qmp_layers=cli.qmp_layers,
                    rounds=defaults.MESSAGE_PASSING_ROUNDS, min_patch_nodes=6, max_patch_nodes=10,
                    patch_radius=defaults.PATCH_RADIUS, max_configurations=defaults.MAX_CONFIGURATIONS,
                    patch_batch_size=defaults.PATCH_BATCH_SIZE,
                    patch_matrix_budget_mb=defaults.PATCH_MATRIX_BUDGET_MB,
                    trees=cli.trees, tune=cli.tune, smoke=smoke)
    if smoke:
        settings.update(epochs=1, min_epochs=0, batch_size=8, width=16, local_hidden=16,
                         mpnn_depth=2, ngnn_radius=1, excitations=3, rounds=1,
                         min_patch_nodes=3, max_patch_nodes=4, patch_radius=2,
                         trees=8, tune=False)
    if not 0 <= settings["min_epochs"] <= settings["epochs"]:
        raise ValueError("--min-epochs must be between 0 and --epochs")
    for name in ("epochs", "patience", "lr_patience", "batch_size", "threads", "width", "local_hidden",
                 "qmp_layers", "excitations", "trees"):
        if settings[name] < 1:
            raise ValueError(f"{name} must be positive")
    return settings


def make_plan(manifest, settings, suite, methods=None, seeds=None, layers=(1, 2), code=None,
              environment=None):
    code = code or implementation_hash()
    available = {c["model_seed"] for c in manifest["cases"]}
    selected = list(seeds) if seeds is not None else [s for s in DEFAULT_SEEDS if s in available]
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= available:
        raise ValueError("Requested seeds are missing, duplicated or absent from the manifest")
    groups = []
    if suite in ("main", "all"):
        groups += [("main", method, settings, selected) for method in MAIN]
    if suite in ("encoding", "all"):
        groups += [("encoding", method, settings, selected) for method in ENCODING]
    parameter_seeds = [PARAMETER_SEED] if PARAMETER_SEED in selected else []
    if suite in ("excitation", "parameters"):
        groups += [("excitation", "gqce", dict(settings, excitations=k), parameter_seeds)
                   for k in dict.fromkeys((2, settings["excitations"]))]
    if suite in ("depth", "parameters"):
        if not layers or any(layer < 1 for layer in layers) or len(set(layers)) != len(layers):
            raise ValueError("Depths must be unique positive integers")
        groups += [("depth", "gqce", dict(settings, qmp_layers=layer), parameter_seeds)
                   for layer in layers]
    if methods:
        if suite == "main":
            groups = [("main", method, settings, selected) for method in methods]
        else:
            groups = [g for g in groups if g[1] in methods]
    jobs = {}
    for group, method, config, group_seeds in groups:
        for case in manifest["cases"]:
            if case["train_fraction"] != 1.0 or case["model_seed"] not in group_seeds:
                continue
            identity = dict(method=method, settings=config, case=case,
                             manifest_id=manifest["manifest_id"], implementation=code,
                             runtime=environment or {"unresolved": True})
            run_id = (f"{method}-k{config['excitations']}-L{config['qmp_layers']}-"
                      f"seed{case['model_seed']}-{digest(identity)[:12]}")
            job = jobs.setdefault(run_id, dict(run_id=run_id, identity=identity, groups=[]))
            if group not in job["groups"]:
                job["groups"].append(group)
    if not jobs:
        raise ValueError("The selection produced no runs; parameter analysis requires seed 2022")
    plan = dict(schema="ppb_experiments_fixed_v3", manifest_id=manifest["manifest_id"],
                smoke=manifest["sources"].get("smoke", False), jobs=list(jobs.values()))
    plan["plan_id"] = digest(plan)
    return plan


def preflight(methods):
    import torch
    import dgl
    import rdkit
    import sklearn
    if "attentivefp" in methods:
        from dgllife.model.gnn import AttentiveFPGNN
        from dgllife.model.readout import AttentiveFPReadout
        assert AttentiveFPGNN and AttentiveFPReadout
    if "lightgbm" in methods:
        import lightgbm
        assert lightgbm.LGBMClassifier
    print(f"[environment] torch={torch.__version__} dgl={dgl.__version__} "
          f"rdkit={rdkit.__version__} sklearn={sklearn.__version__}")


def run(cli):
    from ppb_experiment_training import runtime_protocol
    manifest = load_manifest(cli.manifest)
    settings = settings_from(cli, manifest["sources"].get("smoke", False))
    plan = make_plan(manifest, settings, cli.suite, cli.methods, cli.seeds, cli.layers,
                     environment=runtime_protocol(settings["device"]))
    output = Path(cli.output or PROJECT_ROOT / "result" /
                  ("ppb_experiments_smoke" if plan["smoke"] else "ppb_experiments"))
    for job in plan["jobs"]:
        print(f"[plan] {','.join(job['groups'])}: {job['run_id']}")
    print(f"[plan] {len(plan['jobs'])} unique jobs; smoke={plan['smoke']}; "
          "--execute launches training")
    if not cli.execute:
        return
    preflight({job["identity"]["method"] for job in plan["jobs"]})
    output.mkdir(parents=True, exist_ok=True)
    plan["manifest_path"] = str(Path(cli.manifest).resolve())
    plan["output_root"] = str(output.resolve())
    execute_plan(plan, output, cli.resume)


def execute_plan(plan, output, resume, collect=True):
    """Run a fixed plan, with optional same-version resumption."""
    output = Path(output)
    plan_path = output / "plans" / f"{plan['plan_id']}.json"
    write_json(plan_path, plan)
    write_json(output / "latest_plan.json", plan)
    for job in plan["jobs"]:
        directory = output / "runs" / job["run_id"]
        directory.mkdir(parents=True, exist_ok=True)
        config = dict(job, manifest_path=plan["manifest_path"])
        config_path = directory / "config.json"
        if config_path.exists() and json.loads(config_path.read_text())["identity"] != job["identity"]:
            raise ValueError("Existing job identity mismatch")
        write_json(config_path, config)
        command = [sys.executable, str(Path(__file__).resolve()), "worker", "--config", str(config_path)]
        if resume:
            command.append("--resume")
        with (directory / f"console_{time.time_ns()}.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                  errors="replace", bufsize=1) as process:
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
                raise subprocess.CalledProcessError(status, command)
    if collect:
        collect_plan(plan_path)


def verify_result(result, manifest, case, directory=None):
    """Validate IDs, labels and probabilities; recompute metrics from exported predictions."""
    import numpy as np
    from ppb_task import classification_metrics, ppb_classes
    splits = ("valid",) if result["identity"].get("phase") == "validation_search" else SPLITS
    if set(result["metrics"]) != set(splits):
        raise ValueError("Result splits differ from the experiment phase")
    for split in splits:
        path = Path(directory or result["directory"]) / f"{split}_predictions.csv"
        if file_digest(path) != result["prediction_sha256"][split]:
            raise ValueError(f"Prediction file changed: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            records = list(csv.DictReader(handle))
        expected = [manifest["rows"][i] for i in case["indices"][split]]
        if ([int(r["row_id"]) for r in records] != [r["row_id"] for r in expected]
                or [r["smiles"] for r in records] != [r["smiles"] for r in expected]):
            raise ValueError("Exported predictions do not match the source rows")
        labels = ppb_classes([r["target"] for r in expected])
        if not np.array_equal(labels, [int(r["label"]) for r in records]):
            raise ValueError("Exported labels changed")
        probabilities = [[float(r[f"prob_{c}"]) for c in range(4)] for r in records]
        for metric, value in classification_metrics(labels, probabilities).items():
            if not np.isclose(value, result["metrics"][split][metric], atol=1e-10):
                raise ValueError("Saved metric differs from exported probabilities")


def process_exists(pid):
    """Read process liveness safely on Windows; os.kill(pid, 0) is POSIX-only here."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.GetExitCodeProcess.restype = wintypes.BOOL
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5  # Access denied: conservatively treat as alive.
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def claim_lock(path, resume):
    if path.exists():
        owner = path.read_text().strip()
        if not owner.isdigit() or process_exists(int(owner)) or not resume:
            raise RuntimeError(f"Job lock exists (owner {owner}); inspect it before starting: {path}")
        # Remove only this job's stale lock, after confirming its process exited.
        if path.read_text().strip() != owner:
            raise RuntimeError("Job lock owner changed while checking it")
        path.unlink()
    with path.open("x") as handle:
        handle.write(str(os.getpid()))


def worker(cli):
    from ppb_experiment_training import run_neural, run_tabular, runtime_protocol
    config_path = Path(cli.config).resolve()
    directory = config_path.parent
    config = json.loads(config_path.read_text())
    identity = config["identity"]
    manifest = load_manifest(config["manifest_path"])
    if identity["manifest_id"] != manifest["manifest_id"]:
        raise ValueError("Data changed after planning")
    if identity["runtime"] != runtime_protocol(identity["settings"]["device"]):
        raise ValueError("Python/package/device environment changed after planning")
    for field, sha in (("graph_relative", "bin_sha256"), ("group_relative", "group_sha256")):
        source = PROJECT_ROOT / manifest["sources"][field].replace("\\", "/")
        if file_digest(source) != manifest["sources"][sha]:
            raise ValueError("Source dataset changed after planning")
    case = next(c for c in manifest["cases"] if c["case_id"] == identity["case"]["case_id"])
    if case != identity["case"]:
        raise ValueError("Job cases changed")
    result_path = directory / "result.json"
    if result_path.exists():
        if not cli.resume:
            raise RuntimeError("Completed run exists; use --resume to verify and reuse")
        result = json.loads(result_path.read_text())
        if result["identity"] != identity:
            raise ValueError("Completed run identity mismatch")
        verify_result(result, manifest, case, directory=directory)
        print(f"[reuse] {config['run_id']}")
        return
    if identity["implementation"] != implementation_hash():
        raise ValueError("Source code changed after planning")
    lock = directory / "RUNNING.lock"
    claim_lock(lock, cli.resume)
    before = time.perf_counter()
    try:
        method, settings = identity["method"], identity["settings"]
        search_only = identity.get("phase") == "validation_search"
        if search_only and method not in ("rf", "lightgbm", "mpnn", "dmpnn", "attentivefp", "ngnn"):
            raise ValueError("Validation search is restricted to the six classical baselines")
        options = {"validation_only": True} if search_only else {}
        if method in ("rf", "lightgbm"):
            result = run_tabular(method, manifest, case, directory, settings,
                                  directory.parent.parent / "feature_cache", **options)
        else:
            result = run_neural(method, manifest, case, directory, settings, PROJECT_ROOT, cli.resume, **options)
        if identity.get("phase") == "fixed_evaluation":
            result["selection"] = "frozen_configuration"
        result.update(identity=identity, directory=str(directory), status="complete",
                       elapsed_seconds=time.perf_counter() - before,
                       prediction_sha256={s: file_digest(directory / f"{s}_predictions.csv") for s in (("valid",) if search_only else SPLITS)})
        verify_result(result, manifest, case, directory=directory)
        write_json(result_path, result)
        split = "valid" if search_only else "test"
        print(f"[complete] {config['run_id']} {split}={result['metrics'][split]}", flush=True)
    finally:
        lock.unlink()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_plan(path):
    plan = json.loads(Path(path).read_text())
    manifest = load_manifest(plan["manifest_path"])
    output = Path(plan["output_root"])
    summary_dir = output / "summaries" / plan["plan_id"]
    summary_dir.mkdir(parents=True, exist_ok=True)
    raw, pending = [], []
    environments = {}
    for job in plan["jobs"]:
        result_path = output / "runs" / job["run_id"] / "result.json"
        if not result_path.exists():
            pending.append(job["run_id"])
            continue
        result = json.loads(result_path.read_text())
        if result["identity"] != job["identity"]:
            raise ValueError("A result does not match the selected plan")
        environment_key = (job["identity"]["method"],
                           job["identity"]["settings"]["excitations"],
                           job["identity"]["settings"]["qmp_layers"],
                           job["identity"]["settings"]["rounds"])
        runtime = job["identity"]["runtime"]
        if environment_key in environments and environments[environment_key] != runtime:
            raise ValueError("Mixed software/device environments in one summary group")
        environments[environment_key] = runtime
        verify_result(result, manifest, job["identity"]["case"], directory=result_path.parent)
        for group in job["groups"]:
            for split, metrics in result["metrics"].items():
                raw.append(dict(plan_id=plan["plan_id"], experiment=group, method=job["identity"]["method"],
                                 depth=job["identity"]["settings"]["qmp_layers"],
                                 excitations=job["identity"]["settings"]["excitations"],
                                 rounds=job["identity"]["settings"]["rounds"],
                                 seed=job["identity"]["case"]["model_seed"], split=split,
                                 smoke=plan["smoke"], **metrics,
                                 parameters=result.get("selected", {}).get("parameter_count", ""),
                                 seconds=result.get("training_seconds", result["elapsed_seconds"]),
                                 training_protocol=job["identity"]["settings"].get(
                                     "stopping_policy", "legacy_shared_counter"),
                                 resumed_from=job["identity"].get("continuation", {}).get(
                                     "source_run_id", ""),
                                 timing_basis=("candidate_training_and_validation" if
                                               "training_seconds" in result else "legacy_session_wall")))
    write_csv(summary_dir / "seed_metrics.csv", raw)
    groups = {}
    for row in raw:
        groups.setdefault((row["experiment"], row["method"], row["excitations"],
                           row["depth"], row["rounds"], row["split"]), []).append(row)
    summary = []
    for (experiment, method, excitations, depth, rounds, split), rows in sorted(groups.items()):
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError("Duplicate seeds in a summary group")
        row = dict(plan_id=plan["plan_id"], experiment=experiment, method=method, depth=depth, split=split,
                    excitations=excitations, rounds=rounds, n=len(rows), smoke=plan["smoke"])
        for metric in ("macro_f1", "balanced_accuracy", "mcc", "accuracy", "ordinal_mae"):
            values = [r[metric] for r in rows]
            row[f"{metric}_mean"] = statistics.mean(values)
            row[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else ""
        timing_bases = {r["timing_basis"] for r in rows}
        row["timing_basis"] = next(iter(timing_bases)) if len(timing_bases) == 1 else "mixed"
        values = [r["seconds"] for r in rows]
        row["seconds_mean"] = statistics.mean(values) if len(timing_bases) == 1 else ""
        row["seconds_sd"] = (statistics.stdev(values) if len(values) > 1 and
                             len(timing_bases) == 1 else "")
        summary.append(row)
    write_csv(summary_dir / "metrics_summary.csv", summary)
    for experiment in ("main", "encoding", "excitation", "depth"):
        write_csv(summary_dir / f"table_{experiment}.csv", [r for r in summary
                   if r["experiment"] == experiment and
                   r["split"] == ("valid" if experiment in ("excitation", "depth") else "test")])
    write_json(summary_dir / "completion.json", dict(plan_id=plan["plan_id"], smoke=plan["smoke"],
                planned=len(plan["jobs"]), complete=len(plan["jobs"]) - len(pending), pending=pending))
    try:
        plot_summaries(summary_dir, summary, plan["smoke"])
    except ImportError:
        print("[collect] CSV saved; install matplotlib for figures")
    write_json(output / "latest_summary.json", dict(plan_id=plan["plan_id"],
                summary_directory=str(summary_dir.resolve()), smoke=plan["smoke"]))
    print(f"[collect] {len(plan['jobs']) - len(pending)}/{len(plan['jobs'])} complete; {summary_dir}")


def plot_summaries(output, summary, smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "pdf.fonttype": 42})
    for experiment in ("main", "encoding", "excitation", "depth"):
        rows = [r for r in summary if r["experiment"] == experiment and
                   r["split"] == ("valid" if experiment in ("excitation", "depth") else "test")]
        if not rows:
            continue
        axis = "excitations" if experiment == "excitation" else "depth"
        rows.sort(key=lambda r: r[axis] if experiment in ("excitation", "depth") else r["method"])
        fig, ax = plt.subplots(figsize=(6, 3.4))
        values = [r["macro_f1_mean"] for r in rows]
        # A one-seed smoke check has no estimated between-seed standard deviation.
        errors = [r["macro_f1_sd"] if r["macro_f1_sd"] != "" else 0 for r in rows]
        if experiment in ("excitation", "depth"):
            ax.plot([r[axis] for r in rows], values, "o-", color="#427F9F")
            ax.set_xlabel("Excitations k" if experiment == "excitation" else "Evolution blocks L")
            ax.set_ylabel("Validation Macro-F1")
            ax.set_title("Single-seed parameter analysis")
        else:
            ax.bar(range(len(rows)), values, yerr=errors, capsize=3,
                   color=["#B38D50" if r["method"] == "gqce" else "#427F9F" for r in rows])
            ax.set_xticks(range(len(rows)), [r["method"] for r in rows], rotation=25, ha="right")
        if experiment not in ("excitation", "depth"):
            ax.set_ylabel("Test Macro-F1")
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
        if smoke:
            ax.set_title("SMOKE CHECK — not a performance benchmark", fontsize=10)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"figure_{experiment}.{suffix}", dpi=200)
        plt.close(fig)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    prepare_p = commands.add_parser("prepare", help="Freeze labels, data hashes and paired splits")
    prepare_p.add_argument("--smoke", action="store_true", help="64 real molecules, separate protocol")
    prepare_p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    prepare_p.add_argument("--output")
    run_p = commands.add_parser("run", help="All runs main/encoding only; parameter suites require explicit selection")
    run_p.add_argument("--manifest", default=str(PROJECT_ROOT / "data/ppb_experiments.json"))
    run_p.add_argument("--suite", choices=["main", "encoding", "excitation", "depth", "parameters", "all"], default="all")
    run_p.add_argument("--methods", choices=METHODS, nargs="+")
    run_p.add_argument("--seeds", type=int, nargs="+")
    run_p.add_argument("--layers", type=int, nargs="+", default=[1, 2])
    run_p.add_argument("--output")
    run_p.add_argument("--execute", action="store_true")
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    run_p.add_argument("--epochs", type=int, default=400)
    run_p.add_argument("--min-epochs", type=int, default=0,
                       help="Minimum epochs before early stopping; default 0 imposes no minimum")
    run_p.add_argument("--patience", type=int, default=20)
    run_p.add_argument("--lr-patience", type=int, default=5,
                       help="Plateau epochs before an LR reduction; independent of early stopping")
    run_p.add_argument("--batch-size", type=int, default=16)
    run_p.add_argument("--threads", type=int, default=4)
    run_p.add_argument("--trees", type=int, default=500)
    run_p.add_argument("--qmp-layers", type=int, default=defaults.CIRCUIT_LAYERS)
    run_p.add_argument("--excitations", type=int, choices=[1, 2, 3, 4], default=defaults.EXCITATIONS)
    run_p.add_argument("--local-hidden", type=int, default=104)
    run_p.add_argument("--no-tune", dest="tune", action="store_false", default=True)
    worker_p = commands.add_parser("worker", help=argparse.SUPPRESS)
    worker_p.add_argument("--config", required=True)
    worker_p.add_argument("--resume", action="store_true")
    collect_p = commands.add_parser("collect", help="Verify predictions and export tables/figures")
    collect_p.add_argument("--plan", default=str(PROJECT_ROOT / "result/ppb_experiments/latest_plan.json"))
    from ppb_hyperparameter_search import add_commands
    add_commands(commands, run_p)
    return p


if __name__ == "__main__":
    arguments = parser().parse_args()
    if arguments.command == "prepare":
        prepare(arguments)
    elif arguments.command == "run":
        run(arguments)
    elif arguments.command == "worker":
        worker(arguments)
    elif arguments.command.startswith("hpo-"):
        from ppb_hyperparameter_search import dispatch
        dispatch(arguments)
    else:
        collect_plan(arguments.plan)
