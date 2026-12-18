"""Sequential k/depth selection with resumable, conservative budget screening.

Inspired by successive halving and PASHA; this small-candidate policy is an
adaptation, not a reproduction of Hyperband, ASHA or PASHA. No test-set selection.
"""

import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

from train_ppb import build_parser, _fix_thread_env
from experiment_config import PROJECT_ROOT
from model_schema import MODEL_VERSION, GRAPH_DATA_TAG
import training_defaults as defaults


def best_trial(trials):
    """Prefer the smaller circuit for exact validation-score ties."""
    return max(trials, key=lambda row: (row["macro_f1"], -row["k"], -row["layers"]))


def budget_score(trial, budget, min_delta=1e-4):
    """Select using observations up to budget, even for a completed reused L=2."""
    best, epoch = -math.inf, 0
    for row in trial["history"]:
        if row["epoch"] <= budget and row["macro_f1"] > best + min_delta:
            best, epoch = row["macro_f1"], row["epoch"]
    if not math.isfinite(best):
        raise ValueError(f"No finite validation observations at budget {budget}")
    return dict(macro_f1=best, best_epoch=epoch)


def protected_candidates(candidates, budget, keep, tolerance, min_delta):
    scores = [budget_score(row, budget, min_delta)["macro_f1"] for row in candidates]
    cutoff = sorted(scores, reverse=True)[min(keep, len(scores)) - 1]
    return {
        (row["k"], row["layers"])
        for row, score in zip(candidates, scores)
        if score >= cutoff - tolerance
    }


def multifidelity_search(
    settings,
    run_trial,
    completed=None,
    save=None,
    stage="all",
    selected_k=None,
    max_layers=3,
    rungs=(40, 80, 160),
    rank_tolerance=0.01,
):
    """Prune only when protected sets agree at adjacent cumulative budgets.

    First rung: observe only. Second: protect top two plus ties. Later: protect
    best plus ties. An unstable protected set defers pruning. Finalists finish
    the common full training policy. Stored histories make restart idempotent.
    ``run_trial(k, layers, settings, budget)`` must resume the latest state.
    """
    maximum = settings["num_epochs"]
    if stage not in ("all", "k", "depth") or max_layers < 3:
        raise ValueError("Invalid search stage or depth limit")
    if not rungs or any(type(x) is not int or x < 1 for x in rungs):
        raise ValueError("Rungs must be positive integers")
    if tuple(sorted(set(rungs))) != tuple(rungs):
        raise ValueError("Rungs must be strictly increasing")
    if not math.isfinite(rank_tolerance) or rank_tolerance < 0:
        raise ValueError("rank_tolerance must be finite and nonnegative")
    budgets = [value for value in rungs if value < maximum]
    trials = [dict(row) for row in (completed or [])]
    cache = {(row["k"], row["layers"]): row for row in trials}
    if len(cache) != len(trials):
        raise ValueError("Duplicate saved circuit configurations")
    min_delta = settings.get("lr_min_delta", 1e-4)

    def persist():
        if save:
            save(trials)

    def evaluate(k, layers, budget):
        key = (k, layers)
        previous = cache.get(key)
        if previous is None or (previous["epoch"] < budget and not previous["complete"]):
            result = dict(run_trial(k, layers, settings, budget), k=k, layers=layers)
            history = result["history"]
            if (
                not history
                or result["epoch"] != history[-1]["epoch"]
                or [row["epoch"] for row in history] != list(range(1, result["epoch"] + 1))
                or not all(math.isfinite(row["macro_f1"]) for row in history)
                or (result["epoch"] < budget and not result["complete"])
            ):
                raise ValueError("Trial returned an invalid or insufficient training history")
            if not result["complete"] and result["epoch"] != budget:
                raise ValueError("Paused trial overshot its requested budget")
            if previous is not None and history[: previous["epoch"]] != previous["history"]:
                raise ValueError("Resumed trial changed its saved training history")
            result.update(budget_score(result, result["epoch"], min_delta))
            result["status"] = "complete" if result["complete"] else "paused"
            result["screening"] = [] if previous is None else previous.get("screening", [])
            if previous is None:
                trials.append(result)
            else:
                trials[trials.index(previous)] = result
            cache[key] = result
            persist()
        return cache[key]

    def select(keys, name):
        active = list(keys)
        for index, budget in enumerate(budgets):
            candidates = [evaluate(k, layers, budget) for k, layers in active]
            protected = set(active)
            reason = "observation_only"
            if index:
                keep = 2 if index == 1 else 1
                current = protected_candidates(candidates, budget, keep, rank_tolerance, min_delta)
                previous = protected_candidates(
                    candidates, budgets[index - 1], keep, rank_tolerance, min_delta
                )
                if current == previous:
                    protected, reason = current, "stable_protected_set"
                else:
                    reason = "ranking_changed_defer_pruning"
            for row in candidates:
                key = (row["k"], row["layers"])
                event = dict(
                    stage=name,
                    budget=budget,
                    **budget_score(row, budget, min_delta),
                    promoted=key in protected,
                    reason=reason,
                )
                events = row.setdefault("screening", [])
                events[:] = [e for e in events if (e["stage"], e["budget"]) != (name, budget)]
                events.append(event)
                if key not in protected and not row["complete"]:
                    row["status"] = "screened_out"
                print(
                    f"[screen] {name} k={key[0]} L={key[1]} budget={budget} "
                    f"macro_f1={event['macro_f1']:.6f} "
                    f"{'retain' if event['promoted'] else 'stop'} ({reason})",
                    flush=True,
                )
            persist()
            active = [key for key in active if key in protected]
        finalists = [evaluate(k, layers, maximum) for k, layers in active]
        if not all(row["complete"] for row in finalists):
            raise ValueError("Final selection requires terminal training results")
        # Screening allocates future work; retain the known terminal result of
        # an already completed L=2 even if its early history did not promote it.
        finalist_keys = {(row["k"], row["layers"]) for row in finalists}
        finalists.extend(
            cache[key] for key in keys if key not in finalist_keys and cache[key]["complete"]
        )
        return best_trial(finalists)

    if stage in ("all", "k"):
        selected = select([(k, 2) for k in (1, 2, 3)], "k")
        chosen_k = selected["k"]
    else:
        if selected_k not in (1, 2, 3):
            raise ValueError("Depth-only search requires --selected_k 1, 2 or 3")
        chosen_k = selected_k
    if stage == "k":
        return trials, selected
    selected = select([(chosen_k, layers) for layers in (1, 2, 3)], "depth")
    # Explicit extension compares fully trained candidates; adding one candidate
    # does not justify another halving tournament.
    while 3 <= selected["layers"] < max_layers:
        extra = evaluate(chosen_k, selected["layers"] + 1, maximum)
        if not extra["complete"]:
            raise ValueError("Boundary extension did not finish")
        previous_depth = selected["layers"]
        selected = best_trial([selected, extra])
        if selected["layers"] == previous_depth:
            break
    return trials, selected


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


@contextmanager
def search_lock(path):
    """OS-released advisory lock; a killed launcher leaves no stale ownership."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if not handle.tell():
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            def acquire():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

        try:
            acquire()
        except OSError as error:
            raise RuntimeError(f"Another launcher owns this search: {path}") from error
        try:
            yield
        finally:
            release()


def main():
    parser = build_parser(include_resume=False)
    parser.description = __doc__
    parser.add_argument("--execute", action="store_true", help="Train; otherwise print the plan")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "result" / "circuit_search")
    parser.add_argument("--stage", choices=("all", "k", "depth"), default="all")
    parser.add_argument("--selected_k", type=int, choices=(1, 2, 3))
    parser.add_argument("--max_layers", type=int, default=3)
    parser.add_argument("--rungs", type=int, nargs="+", default=[40, 80, 160])
    parser.add_argument(
        "--rank_tolerance",
        type=float,
        default=0.01,
        help="Macro-F1 tie band (0.01 = one percentage point)",
    )
    cli = parser.parse_args()
    if cli.times != 1 or cli.variant != "quantum":
        parser.error("Circuit screening uses --times 1 --variant quantum")
    if cli.excitations != defaults.EXCITATIONS or cli.qmp_layers != defaults.CIRCUIT_LAYERS:
        parser.error("k/L are set by this search; use --selected_k for depth-only search")
    if cli.stage == "depth" and cli.selected_k is None:
        parser.error("--stage depth requires --selected_k")
    if cli.max_layers < 3 or cli.num_epochs < 1:
        parser.error("--max_layers >= 3 and --num_epochs >= 1 are required")
    if sorted(set(cli.rungs)) != cli.rungs or any(x < 1 for x in cli.rungs):
        parser.error("--rungs must be positive and strictly increasing")
    if not math.isfinite(cli.rank_tolerance) or cli.rank_tolerance < 0:
        parser.error("--rank_tolerance must be finite and nonnegative")
    if cli.epoch_budget is not None or cli.min_train_epochs:
        parser.error("The search manages epoch_budget and min_train_epochs")
    if cli.benchmark_manifest or cli.benchmark_case:
        parser.error("Circuit screening uses the complete original training/validation splits")
    budgets = [value for value in cli.rungs if value < cli.num_epochs]
    print(
        f"[plan] seed={cli.seed}; no test evaluation; cumulative rungs={budgets}; max={cli.num_epochs}",
        flush=True,
    )
    print("[plan] k=1,2,3 at L=2; then L=1,3 at selected k (5 unique configurations)", flush=True)
    print(
        f"[plan] tolerance={cli.rank_tolerance}; unstable rankings defer pruning; latest-state continuation",
        flush=True,
    )
    if not cli.execute:
        return
    _fix_thread_env("OMP_NUM_THREADS")
    _fix_thread_env("MKL_NUM_THREADS")
    from ppb_training import train_classifier
    from benchmark_data import file_digest

    settings = vars(cli).copy()
    for key in (
        "execute",
        "output",
        "stage",
        "selected_k",
        "max_layers",
        "resume",
        "validation_only",
        "excitations",
        "qmp_layers",
        "rungs",
        "rank_tolerance",
        "epoch_budget",
        "min_train_epochs",
    ):
        settings.pop(key, None)
    settings.update(
        evaluate_test=False,
        max_configurations=max(2048, cli.max_configurations),
        # An individual early stop is allowed only after the last screening rung,
        # so retained candidates have equal cumulative budgets at every comparison.
        min_train_epochs=budgets[-1] if budgets else 0,
    )
    data_tag = f"{cli.task_name}_{GRAPH_DATA_TAG}"
    suffix = "_scaffold" if cli.split_type == "scaffold" else ""
    sources = PROJECT_ROOT / "data" / "graph_data"
    identity = dict(
        model_version=MODEL_VERSION,
        settings=settings,
        protocol=dict(
            name="conservative_successive_halving_v1",
            rungs=cli.rungs,
            rank_tolerance=cli.rank_tolerance,
        ),
        data={
            ext: file_digest(sources / (data_tag + suffix + ext)) for ext in (".bin", "_group.csv")
        },
        code={path.name: file_digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
    )
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    report_path = cli.output / f"search-{digest}.json"

    def save(trials, selected=None):
        atomic_json(report_path, dict(identity=identity, trials=trials, selected=selected))

    def run_trial(k, layers, recipe, budget):
        print(f"[trial] k={k}, L={layers}, cumulative budget={budget}", flush=True)
        started = time.perf_counter()
        output = train_classifier(
            **recipe, excitations=k, qmp_layers=layers, epoch_budget=budget, resume="auto"
        )
        return dict(
            **output["progress"][0],
            directories=output["directories"],
            last_call_seconds=time.perf_counter() - started,
        )

    with search_lock(report_path.with_suffix(".lock")):
        if report_path.exists():
            previous = json.loads(report_path.read_text(encoding="utf-8"))
            if previous["identity"] != identity:
                raise ValueError("Saved search identity mismatch")
            completed = previous["trials"]
            for row in completed:
                model_dir = Path(row["directories"]["model_dir"])
                for ending in ("latest", "early_stop"):
                    path = model_dir / f"{data_tag}_1_{ending}.pth"
                    if not path.is_file():
                        raise ValueError(f"Saved trial is missing its checkpoint: {path}")
        else:
            completed = []
        trials, selected = multifidelity_search(
            settings,
            run_trial,
            completed,
            save,
            cli.stage,
            cli.selected_k,
            cli.max_layers,
            cli.rungs,
            cli.rank_tolerance,
        )
        save(trials, selected)
    print(
        f"[selected] k={selected['k']} L={selected['layers']} validation_macro_f1={selected['macro_f1']:.6f}",
        flush=True,
    )
    print(
        f"[cost] unique configurations={len(trials)}; actual epochs={sum(row['epoch'] for row in trials)}",
        flush=True,
    )
    if cli.stage != "k" and selected["layers"] == cli.max_layers:
        print(
            f"[boundary] Extend --max_layers to {cli.max_layers + 1} to check the next depth.",
            flush=True,
        )
    print(f"[report] {report_path}", flush=True)


if __name__ == "__main__":
    main()
