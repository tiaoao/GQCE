"""BBBP training: a fixed split, binary labels and validation ROC-AUC selection.

The molecular encoder is the existing GQCE implementation. PPB label binning,
four-class metrics and PPB checkpoint directories are deliberately not used.
"""

import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from bbbp_data import load_datasets
from bbbp_task import (
    BinaryPredictionHead,
    binary_classification_weights,
    binary_metrics,
    label_contract,
)
from gqce_model import GQCE
from graph_utils import collate_molgraphs, set_random_seed
from inference import graph_forward
from ppb_training import (
    atomic_save,
    build_optimizer,
    capture_rng_state,
    patch_coverage,
    restore_rng_state,
)


SCHEMA = "gqce_bbbp_fixed_split_v1"
SELECTION_METRIC = "roc_auc"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def source_digest():
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for name in (
        "bbbp_experiments.py", "bbbp_data.py", "bbbp_task.py", "bbbp_training.py",
        "gqce_model.py", "local_quantum_encoder.py", "fixed_excitation.py",
        "graph_utils.py", "build_data.py", "ppb_training.py", "inference.py",
        "prediction_head.py", "model_schema.py", "training_defaults.py",
    ):
        digest.update(name.encode())
        digest.update((root / name).read_bytes())
    return digest.hexdigest()


def resolve_device(requested):
    device = "cuda" if requested == "auto" and torch.cuda.is_available() else requested
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu or a CUDA environment")
    return device


def environment(device):
    versions = {}
    for package in ("torch", "dgl", "rdkit", "numpy", "scikit-learn"):
        versions[package] = importlib.metadata.version(package)
    return dict(
        python=platform.python_version(), platform=platform.platform(), packages=versions,
        device=device, accelerator=torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
    )


def build_bbbp_model(settings):
    """Reuse the quantum core; replace the entire PPB head, including its loss."""
    width = settings["width"]
    model = GQCE(
        atom_hidden_feats=width, node_out_feats=width, head_hidden_feats=width,
        head_dropout=settings["dropout"], local_qmp_dropout=settings["dropout"],
        local_operator=settings["variant"], local_qmp_excitations=settings["k"],
        local_qmp_layers=settings["layers"], message_passing_rounds=settings["rounds"],
        local_qmp_min_patch_nodes=settings["min_patch_nodes"],
        local_qmp_max_patch_nodes=settings["max_patch_nodes"],
        patch_radius=settings["patch_radius"], max_configurations=settings["max_configurations"],
        patch_batch_size=settings["patch_batch_size"],
        patch_matrix_budget_mb=settings["patch_matrix_budget_mb"], head_type="softmax",
    )
    with torch.random.fork_rng(devices=[]):
        model.classical_head = BinaryPredictionHead(
            2 * width, projection_dropout=settings["dropout"], hidden_feats=width,
        )
    return model


def make_loader(dataset, batch_size, generator=None, shuffle=False):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
        collate_fn=collate_molgraphs, num_workers=0,
    )


def evaluate_binary(model, dataset, settings, prediction_path=None):
    """AUROC consumes P(y=1), never thresholded predictions or PPB grades."""
    model.eval()
    probabilities, labels, records = [], [], []
    loss_sum = 0.0
    with torch.no_grad():
        for smiles, graph, targets, _, _ in make_loader(dataset, settings["batch_size"]):
            logits = graph_forward(model, graph, settings["device"], return_logits=True)
            loss = model.classical_head.loss(logits, targets.to(settings["device"]))
            matrix = logits.softmax(-1).cpu().numpy()
            probabilities.append(matrix)
            labels.extend(targets.tolist())
            loss_sum += float(loss) * len(smiles)
            if prediction_path is not None:
                for smi, label, probability in zip(smiles, targets.tolist(), matrix):
                    records.append(dict(
                        prediction_row_id=len(records), smiles=smi, label=int(label), probability_0=float(probability[0]),
                        probability_1=float(probability[1]), prediction=int(probability.argmax()),
                    ))
    if not labels:
        raise ValueError("Cannot evaluate an empty BBBP split")
    report = binary_metrics(labels, np.concatenate(probabilities))
    report["loss"] = loss_sum / len(labels)
    report["n"] = len(labels)
    if prediction_path is not None:
        path = Path(prediction_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return report


def train_binary_epoch(model, loader, optimizer, class_weights, device):
    model.train()
    total, count = 0.0, 0
    for smiles, graph, targets, _, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = graph_forward(model, graph, device, return_logits=True)
        loss = model.classical_head.loss(logits, targets.to(device), class_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite BBBP training loss")
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(smiles)
        count += len(smiles)
    if count == 0:
        raise ValueError("Cannot train an empty BBBP split")
    return total / count


def write_history(path, history):
    if not history:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def fit_model(datasets, settings, directory, identity, seed, resume=False):
    """Fit with training/validation only. The caller evaluates test after selection."""
    if set(datasets) != {"training", "valid"}:
        raise ValueError("fit_model accepts training and valid only; test is evaluated afterwards")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = directory / "latest.pt", directory / "best.pt"
    if latest_path.exists() and not resume:
        raise FileExistsError(f"Existing run: {directory}; use --resume")
    set_random_seed(seed)
    model = build_bbbp_model(settings).to(settings["device"])
    coverage = patch_coverage(model, datasets)
    write_json(directory / "patch_coverage.json", coverage)
    for dataset in datasets.values():
        for _, graph, *_ in dataset:
            model.local_qmp.prepare_graph(graph)
    counts = np.bincount([int(row[2]) for row in datasets["training"]], minlength=2)
    weights = binary_classification_weights(counts, settings["class_weight"], settings["device"])
    generator = torch.Generator()
    loader = make_loader(datasets["training"], settings["batch_size"], generator, shuffle=True)
    optimizer = build_optimizer(model, settings["learning_rates"][0], settings["weight_decay"])
    best, plateau_best, best_epoch = -math.inf, -math.inf, 0
    stage, lr_wait, stop_wait, start = 0, 0, 0, 1
    history, complete, best_state = [], False, None
    if resume and latest_path.exists():
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("BBBP checkpoint identity differs from the current data/configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng_state(state["rng"])
        best, plateau_best = state["best"], state["plateau_best"]
        best_epoch, stage = state["best_epoch"], state["stage"]
        lr_wait, stop_wait = state["lr_wait"], state["stop_wait"]
        history, complete = state["history"], state["complete"]
        best_state = state["best_checkpoint"]
        if (best_state["identity"] != identity or best_state["epoch"] != best_epoch
                or best_state["validation_roc_auc"] != best):
            raise ValueError("Committed BBBP best checkpoint is inconsistent with latest state")
        # latest.pt commits the epoch and its selected model together. An
        # interrupted write may have left standalone best.pt one epoch ahead.
        atomic_save(best_state, best_path)
        start = state["epoch"] + 1
    for epoch in range(start, settings["epochs"] + 1):
        if complete:
            break
        before = time.perf_counter()
        generator.manual_seed(seed * 1000003 + epoch)
        epoch_lr = optimizer.param_groups[0]["lr"]
        loss = train_binary_epoch(model, loader, optimizer, weights, settings["device"])
        validation = evaluate_binary(model, datasets["valid"], settings)
        score = float(validation[SELECTION_METRIC])
        if not math.isfinite(score):
            raise ValueError("Validation AUROC must be finite and contain both label classes")
        if score > best:
            best, best_epoch = score, epoch
            best_state = dict(
                identity=identity,
                model={name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
                epoch=epoch,
                validation_roc_auc=score, selection_metric=SELECTION_METRIC,
            )
            atomic_save(best_state, best_path)
        if score > plateau_best + settings["min_delta"]:
            plateau_best, lr_wait, stop_wait = score, 0, 0
        else:
            lr_wait += 1
            stop_wait += 1
        if lr_wait >= settings["lr_patience"] and stage + 1 < len(settings["learning_rates"]):
            stage += 1
            lr_wait = 0
            for group in optimizer.param_groups:
                group["lr"] = settings["learning_rates"][stage]
        complete = stop_wait >= settings["patience"] or epoch == settings["epochs"]
        reason = "early_stopping" if stop_wait >= settings["patience"] else (
            "max_epochs" if epoch == settings["epochs"] else "running"
        )
        history.append(dict(
            epoch=epoch, training_loss=loss, validation_loss=validation["loss"],
            validation_roc_auc=score, validation_macro_f1=validation["macro_f1"],
            best_validation_roc_auc=best, best_epoch=best_epoch, learning_rate=epoch_lr,
            next_learning_rate=optimizer.param_groups[0]["lr"], lr_wait=lr_wait,
            stop_wait=stop_wait, seconds=time.perf_counter() - before, stop_reason=reason,
        ))
        atomic_save(dict(
            identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
            rng=capture_rng_state(), epoch=epoch, best=best, plateau_best=plateau_best,
            best_epoch=best_epoch, stage=stage, lr_wait=lr_wait, stop_wait=stop_wait,
            history=history, complete=complete, best_checkpoint=best_state,
        ), latest_path)
        write_history(directory / "history.csv", history)
        print(
            f"[BBBP seed={seed}] epoch={epoch} loss={loss:.5f} val_AUROC={score:.5f} "
            f"best={best:.5f} lr={epoch_lr:g} seconds={history[-1]['seconds']:.2f}", flush=True,
        )
    state = torch.load(best_path, map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError("Best BBBP checkpoint identity mismatch")
    model.load_state_dict(state["model"])
    return model, dict(
        best_epoch=state["epoch"], validation_roc_auc=state["validation_roc_auc"],
        final_epoch=history[-1]["epoch"], stop_reason=history[-1]["stop_reason"],
        training_seconds=sum(row["seconds"] for row in history),
        parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
        training_class_counts=counts.tolist(),
        training_class_weights=None if weights is None else weights.cpu().tolist(),
    )


def smoke_subset(datasets, limit=8):
    """A labelled engineering check, separate from all formal result paths."""
    selected = {}
    for split, rows in datasets.items():
        indices = []
        for label in (0, 1):
            candidates = (i for i, row in enumerate(rows) if int(row[2]) == label)
            indices.extend(sorted(candidates, key=lambda i: (rows[i][1].num_nodes(), i))[:limit // 2])
        selected[split] = [rows[i] for i in sorted(indices)]
        if set(int(row[2]) for row in selected[split]) != {0, 1}:
            raise ValueError(f"Smoke split {split} needs both classes")
    return selected


def experiment_identity(manifest, settings, seed):
    return dict(
        schema=SCHEMA, task="BBBP", target_contract=label_contract(),
        manifest_id=manifest["manifest_id"], split_seed=manifest["split_seed"],
        model_seed=seed, settings=settings, implementation_sha256=source_digest(),
        selection_metric=SELECTION_METRIC, runtime=environment(settings["device"]),
    )


def identity_digest(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]


def train_seed(manifest_path, settings, seed, output_root, resume=False):
    manifest, _ = load_datasets(manifest_path, splits=())
    validate_training_manifest(manifest)
    manifest, datasets = load_datasets(manifest_path, splits=("training", "valid"))
    if settings["smoke"]:
        datasets = smoke_subset(datasets)
    identity = experiment_identity(manifest, settings, seed)
    directory = Path(output_root) / ("smoke" if settings["smoke"] else "formal") / (
        f"{settings['variant']}-seed{seed}-{identity_digest(identity)}"
    )
    result_path = directory / "result.json"
    if result_path.exists():
        if not resume:
            raise FileExistsError(f"Completed run exists: {directory}; use --resume to reuse it")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["identity"] != identity:
            raise ValueError("Saved BBBP result identity mismatch")
        return result
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", identity)
    print(f"[BBBP] fixed split_seed={manifest['split_seed']}, model_seed={seed}; {directory}", flush=True)
    model, training = fit_model(datasets, settings, directory, identity, seed, resume)
    validation = evaluate_binary(model, datasets["valid"], settings, directory / "valid_predictions.csv")
    # No test labels or metrics participate in fitting or checkpoint selection.
    _, test_data = load_datasets(manifest_path, splits=("test",))
    if settings["smoke"]:
        test_data = smoke_subset(test_data)
    test_coverage = patch_coverage(model, test_data)
    write_json(directory / "test_patch_coverage.json", test_coverage)
    test = evaluate_binary(model, test_data["test"], settings, directory / "test_predictions.csv")
    result = dict(
        identity=identity, training=training, validation=validation, test=test,
        checkpoint=str(directory / "best.pt"), result_kind="smoke" if settings["smoke"] else "formal",
    )
    write_json(result_path, result)
    print(f"[BBBP seed={seed}] test_AUROC={test['roc_auc']:.5f}", flush=True)
    return result


def validate_training_manifest(manifest):
    """Respect the selected release policy; loading already checks hashes and splits."""
    if manifest["cleaning"] not in ("published", "deduplicated"):
        raise ValueError("Unknown BBBP data policy")


def summarize(results, output_path):
    if not results:
        raise ValueError("No BBBP runs to summarize")
    common = results[0]["identity"]
    for result in results[1:]:
        identity = result["identity"]
        for key in ("manifest_id", "settings", "implementation_sha256", "runtime"):
            if identity[key] != common[key]:
                raise ValueError(f"Cannot aggregate BBBP runs with different {key}")
    seeds = [item["identity"]["model_seed"] for item in results]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate training seeds cannot count as repeated runs")
    metrics = {}
    for key in ("roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "macro_f1", "mcc"):
        values = [float(item["test"][key]) for item in results]
        metrics[key] = dict(
            mean=float(np.mean(values)), std=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            values=values,
        )
    summary = dict(
        task="BBBP", result_kind=results[0]["result_kind"], repeat_type="training_seeds_fixed_split",
        n_runs=len(results), model_seeds=seeds, split_seed=common["split_seed"],
        manifest_id=common["manifest_id"], settings=common["settings"],
        selection_metric=SELECTION_METRIC, test_metrics=metrics,
        checkpoints=[item["checkpoint"] for item in results],
        baseline_comparison="Literature scores are external references, not rerun matched-split baselines.",
    )
    output_path = Path(output_path)
    write_json(output_path, summary)
    with output_path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("metric", "mean", "sample_std", "n_runs"))
        for metric, values in metrics.items():
            writer.writerow((metric, values["mean"], values["std"], len(results)))
    return summary
