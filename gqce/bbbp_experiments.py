"""Separate BBBP experiment; PPB commands and checkpoints stay unchanged."""

import argparse
import json
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEEDS = (2022, 2032, 2042)


def parser():
    command = argparse.ArgumentParser(description="GQCE BBBP binary classification experiment")
    actions = command.add_subparsers(dest="command", required=True)
    prepare = actions.add_parser("prepare", help="Prepare and freeze one random 80/10/10 split")
    prepare.add_argument("--csv", type=Path, help="Optional CSV containing smiles and p_np")
    prepare.add_argument("--split-seed", type=int, default=2022)
    prepare.add_argument("--cleaning", choices=("published", "deduplicated"), default="published")
    for name in ("plan", "train"):
        action = actions.add_parser(name, help="Preview runs" if name == "plan" else "Train BBBP GQCE")
        action.add_argument("--manifest", type=Path, default=Path("data/bbbp/manifest.json"))
        action.add_argument("--output-root", type=Path, default=Path("result/bbbp"))
        action.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
        action.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        action.add_argument("--variant", choices=("quantum", "identity"), default="quantum")
        for flag, default in (
            ("epochs", 400), ("batch-size", 16), ("width", 128), ("k", 3),
            ("layers", 2), ("rounds", 2), ("min-patch-nodes", 6), ("max-patch-nodes", 10),
            ("patch-radius", 4), ("max-configurations", 2048), ("patch-batch-size", 256),
            ("patch-matrix-budget-mb", 1024), ("threads", 4), ("lr-patience", 5),
            ("patience", 20),
        ):
            action.add_argument("--" + flag, type=int, default=default)
        action.add_argument("--learning-rates", type=float, nargs="+", default=[0.001, 0.0005, 0.0001])
        action.add_argument("--dropout", type=float, default=0.1)
        action.add_argument("--weight-decay", type=float, default=1e-4)
        action.add_argument("--min-delta", type=float, default=1e-4)
        action.add_argument("--class-weight", choices=("none", "balanced", "sqrt_balanced"),
                            default="sqrt_balanced")
        action.add_argument("--smoke", action="store_true", help="Tiny engineering check, not a paper result")
        action.add_argument("--resume", action="store_true", help="Resume/reuse the exact same run identity")
    return command


def project_path(path):
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def settings_from_args(args):
    from bbbp_training import resolve_device

    excluded = {"command", "manifest", "output_root", "seeds", "resume"}
    settings = {key: value for key, value in vars(args).items() if key not in excluded}
    if args.smoke:
        settings.update(epochs=1, batch_size=2, width=16, min_patch_nodes=3,
                        max_patch_nodes=4, patch_radius=1, patch_batch_size=16,
                        patch_matrix_budget_mb=128)
    settings["device"] = resolve_device(settings["device"])
    for key in (
        "epochs", "batch_size", "width", "k", "layers", "rounds", "min_patch_nodes",
        "max_patch_nodes", "patch_radius", "max_configurations", "patch_batch_size",
        "patch_matrix_budget_mb", "threads", "lr_patience", "patience",
    ):
        if settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    if settings["k"] > 4:
        raise ValueError("--k must be between 1 and 4")
    if not settings["min_patch_nodes"] <= settings["max_patch_nodes"] <= 10:
        raise ValueError("Require 1 <= min_patch_nodes <= max_patch_nodes <= 10")
    if not 0 <= settings["dropout"] < 1 or any(
        not math.isfinite(settings[key]) or settings[key] < 0 for key in ("weight_decay", "min_delta")
    ):
        raise ValueError("Invalid dropout, weight decay or minimum improvement")
    rates = settings["learning_rates"]
    if any(not 0 < rate < float("inf") for rate in rates) or any(
        left <= right for left, right in zip(rates, rates[1:])
    ):
        raise ValueError("Learning rates must be finite, positive and strictly decreasing")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        raise ValueError("Training seeds must be distinct unsigned 32-bit integers")
    return settings


def main(argv=None):
    args = parser().parse_args(argv)
    from bbbp_data import load_datasets, prepare_dataset

    if args.command == "prepare":
        path = prepare_dataset(PROJECT_ROOT, args.csv, args.split_seed, args.cleaning)
        manifest, _ = load_datasets(path, splits=())
        print(json.dumps(dict(
            manifest=str(path), manifest_id=manifest["manifest_id"],
            split_seed=manifest["split_seed"], sample_counts=manifest["sample_counts"],
            class_counts=manifest["counts"], cleaning=manifest["cleaning"],
            cross_split_canonical_overlap_count=manifest["cross_split_canonical_overlap_count"],
        ), indent=2))
        return
    from bbbp_training import experiment_identity, identity_digest, summarize, train_seed
    import torch

    manifest_path = project_path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Prepare BBBP first: python gqce/bbbp_experiments.py prepare; missing {manifest_path}")
    manifest, _ = load_datasets(manifest_path, splits=())
    settings = settings_from_args(args)
    torch.set_num_threads(settings["threads"])
    output_root = project_path(args.output_root)
    plan = dict(
        task="BBBP", result_kind="smoke" if args.smoke else "formal", variant=args.variant,
        manifest=str(manifest_path), manifest_id=manifest["manifest_id"],
        fixed_split_seed=manifest["split_seed"], training_seeds=args.seeds,
        n_runs=len(args.seeds), sample_counts=manifest["sample_counts"],
        class_counts=manifest["counts"], selection_metric="validation_roc_auc",
        repeat_type="training_seeds_fixed_split", settings=settings, output_root=str(output_root),
        cross_split_canonical_overlap_count=manifest["cross_split_canonical_overlap_count"],
    )
    print(json.dumps(plan, indent=2), flush=True)
    if args.command == "plan":
        return
    results = [train_seed(manifest_path, settings, seed, output_root, args.resume) for seed in args.seeds]
    identities = [identity_digest(experiment_identity(manifest, settings, seed)) for seed in args.seeds]
    import hashlib

    group_id = hashlib.sha256(json.dumps(identities).encode()).hexdigest()[:12]
    summary_path = output_root / ("smoke" if args.smoke else "formal") / f"summary-{group_id}.json"
    summary = summarize(results, summary_path)
    metric = summary["test_metrics"]["roc_auc"]
    spread = "n/a" if metric["std"] is None else f"{metric['std']:.5f}"
    print(f"BBBP {summary['result_kind']}: AUROC={metric['mean']:.5f} sample_std={spread}; {summary_path}")


if __name__ == "__main__":
    main()
