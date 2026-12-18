"""Fit candidates using training/validation only, then evaluate the selected model."""

import csv
import importlib.metadata
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark_baselines import (forest_probabilities, rf_ready_matrix, rf_safe_features,
                                 save_predictions)
from benchmark_data import SPLITS, digest, file_digest, write_json
from ppb_baselines import build_comparison_model, prepare_model_graph
from graph_utils import collate_molgraphs, set_random_seed
from inference import evaluate_loader
from ppb_task import classification_metrics, classification_report, ppb_classes, prediction_records
from ppb_training import (atomic_save, build_optimizer, capture_rng_state,
                         classification_weights, restore_rng_state, train_epoch)


def environment_versions():
    versions = {}
    for name in ("torch", "dgl", "dgllife", "rdkit", "numpy", "scikit-learn", "lightgbm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def runtime_protocol(requested_device):
    device = requested_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return dict(packages=environment_versions(), python=platform.python_version(),
                platform=platform.system(), effective_device=device,
                accelerator=torch.cuda.get_device_name(0) if device == "cuda" else platform.machine())


def load_datasets(manifest, case, project_root, splits=SPLITS):
    """Use immutable source IDs; smoke subsets never silently change formal splits."""
    from dgl.data.utils import load_graphs

    sources = manifest["sources"]
    graph_path = project_root / sources["graph_relative"].replace("\\", "/")
    group_path = project_root / sources["group_relative"].replace("\\", "/")
    if file_digest(graph_path) != sources["bin_sha256"] or file_digest(group_path) != sources["group_sha256"]:
        raise ValueError("Source data changed; prepare a new manifest")
    graphs, info = load_graphs(str(graph_path))
    with group_path.open(newline="", encoding="utf-8-sig") as handle:
        groups = list(csv.DictReader(handle))
    targets = info["labels"].reshape(-1)
    if len(graphs) != len(groups) or len(graphs) != len(targets):
        raise ValueError("Graph/label/group count mismatch")
    datasets = {}
    for split in splits:
        items = []
        for index in case["indices"][split]:
            row = manifest["rows"][index]
            source_id = row.get("source_row_id", row["row_id"])
            if (groups[source_id]["smiles"] != row["smiles"]
                    or groups[source_id]["group"] != split
                    or abs(float(targets[source_id]) - row["target"]) > 1e-7):
                raise ValueError(f"Source row alignment failed: {source_id}")
            graph = graphs[source_id]
            if set(graph.edata) != {"edge"} or graph.ndata["node"].shape[1] != 40:
                raise ValueError("Expected bonds_v2 graphs with 40 atom features")
            items.append([row["smiles"], graph, targets[source_id], -1, row["smiles"]])
        datasets[split] = items
    return datasets


def candidates_for(method, settings):
    """Validation-only choices. Fixed quantum/encoding/depth protocols stay fixed."""
    if settings["tune"] and method in ("mpnn", "dmpnn", "attentivefp", "ngnn"):
        return [dict(settings, mpnn_depth=depth) for depth in (2, 3)]
    return [dict(settings)]


def fit_candidate(method, settings, datasets, directory, seed, resume, device):
    if settings.get("stopping_policy") != "independent_plateau_v1":
        raise ValueError("Expected independent_plateau_v1; legacy settings require explicit migration")
    directory.mkdir(parents=True, exist_ok=True)
    set_random_seed(seed)
    model = build_comparison_model(method, settings).to(device)
    for dataset in datasets.values():
        for _, graph, *_ in dataset:
            prepare_model_graph(model, graph)
    generator = torch.Generator()
    loader = DataLoader(datasets["training"], batch_size=settings["batch_size"], shuffle=True,
                        generator=generator, collate_fn=collate_molgraphs)
    validation_loader = DataLoader(datasets["valid"], batch_size=settings["batch_size"],
                                   collate_fn=collate_molgraphs)
    labels = ppb_classes([float(row[2]) for row in datasets["training"]])
    counts = np.bincount(labels, minlength=4)
    weights = classification_weights(counts, settings["class_weight"], device)
    optimizer = build_optimizer(model, settings["lr_stages"][0], settings["weight_decay"])
    identity = digest(dict(method=method, settings=settings, seed=seed))
    latest_path, best_path = directory / "latest.pt", directory / "best.pt"
    start, stage, best, best_epoch, history = 1, 0, -float("inf"), 0, []
    early_stop_wait, lr_wait = 0, 0
    complete = False
    stop_reason = ""
    migration = None
    if latest_path.exists():
        if not resume:
            raise RuntimeError(f"Checkpoint already exists; use --resume: {directory}")
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Candidate checkpoint configuration changed")
        if state.get("stopping_policy") != "independent_plateau_v1":
            raise ValueError("Legacy shared-counter checkpoint requires explicit protocol migration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng_state(state["rng"])
        start = state["epoch"] + 1
        stage, early_stop_wait, lr_wait, best, best_epoch, history, complete, stop_reason = (
            state[key] for key in ("stage", "early_stop_wait", "lr_wait", "best", "best_epoch",
                                   "history", "complete", "stop_reason")
        )
        migration = state.get("protocol_migration")
        print(f"[{method}] resume epoch={state['epoch']} best_epoch={best_epoch} "
              f"early_stop_wait={early_stop_wait}/{settings['patience']} complete={complete} "
              f"stop={stop_reason or 'pending'}", flush=True)
    args = {"device": device}
    for epoch in (() if complete else range(start, settings["epochs"] + 1)):
        before = time.perf_counter()
        generator.manual_seed(seed + epoch)
        loss = train_epoch(args, model, loader, optimizer, weights)
        validation = evaluate_loader(args, model, validation_loader)
        score = validation["metrics"]["macro_f1"]
        if not np.isfinite(score):
            raise FloatingPointError("Nonfinite validation score")
        if score > best + settings["min_delta"]:
            best, best_epoch = score, epoch
            early_stop_wait = lr_wait = 0
            atomic_save(dict(model=model.state_dict(), settings=settings, method=method,
                             validation=validation, epoch=epoch, identity=identity), best_path)
        else:
            early_stop_wait += 1
            lr_wait += 1
        # Decide whether to stop before scheduling an LR that would never be used.
        stop_reason = ("early_stop" if epoch >= settings["min_epochs"] and
                       early_stop_wait >= settings["patience"] else
                       "max_epochs" if epoch == settings["epochs"] else "")
        stop = bool(stop_reason)
        epoch_lr = optimizer.param_groups[0]["lr"]
        if not stop and lr_wait >= settings["lr_patience"] and stage + 1 < len(settings["lr_stages"]):
            stage += 1
            lr_wait = 0
            for group in optimizer.param_groups:
                group["lr"] = settings["lr_stages"][stage]
            print(f"[{method}] lr_reduce epoch={epoch} lr={epoch_lr:g}->"
                  f"{settings['lr_stages'][stage]:g} "
                  f"early_stop_wait={early_stop_wait}/{settings['patience']}", flush=True)
        history.append(dict(epoch=epoch, train_loss=loss, val_loss=validation["loss"],
                            val_macro_f1=score, lr=epoch_lr,
                            next_lr=optimizer.param_groups[0]["lr"],
                            early_stop_wait=early_stop_wait, lr_wait=lr_wait,
                            training_protocol="independent_plateau_v1",
                            stop_reason=stop_reason,
                            seconds=time.perf_counter() - before))
        atomic_save(dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         rng=capture_rng_state(), epoch=epoch, stage=stage,
                         early_stop_wait=early_stop_wait, lr_wait=lr_wait,
                         best=best, best_epoch=best_epoch, history=history, complete=stop,
                         stopping_policy="independent_plateau_v1", stop_reason=stop_reason,
                         protocol_migration=migration), latest_path)
        write_candidate_history(directory / "history.csv", history)
        print(f"[{method}] epoch={epoch} val_macro_f1={score:.5f} best={best:.5f} "
              f"lr={epoch_lr:g} next_lr={optimizer.param_groups[0]['lr']:g} "
              f"early_stop_wait={early_stop_wait}/{settings['patience']} "
              f"lr_wait={lr_wait} lr_stage={stage + 1}/{len(settings['lr_stages'])} "
              f"seconds={history[-1]['seconds']:.2f}", flush=True)
        if stop:
            print(f"[{method}] stop={stop_reason} epoch={epoch} best_epoch={best_epoch} "
                  f"best={best:.5f}", flush=True)
            break
    best_state = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"])
    return model, dict(validation_macro_f1=best, best_epoch=best_epoch,
                       final_epoch=history[-1]["epoch"], stop_reason=stop_reason,
                       training_seconds=sum(row["seconds"] for row in history),
                       protocol_migration=migration,
                       parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       class_counts=counts.tolist(),
                       class_weights=None if weights is None else weights.cpu().tolist(),
                       settings=settings, checkpoint=str(best_path))


def write_candidate_history(path, history):
    # A migrated history contains explicit old/new protocol labels.
    fields = list(dict.fromkeys(key for row in history for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def run_neural(method, manifest, case, directory, settings, project_root, resume, validation_only=False):
    device = settings["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(settings["threads"])
    datasets = (load_datasets(manifest, case, project_root, splits=("training", "valid"))
                if validation_only else load_datasets(manifest, case, project_root))
    trials, best_model, selected = [], None, None
    for number, candidate in enumerate(candidates_for(method, settings)):
        model, trial = fit_candidate(method, candidate, datasets, directory / f"candidate_{number}",
                                     case["model_seed"], resume, device)
        trials.append(trial)
        if selected is None or trial["validation_macro_f1"] > selected["validation_macro_f1"]:
            best_model, selected = model, trial
        else:
            del model
    # Test predictions are only produced after the validation-only candidate selection.
    predictions, reports = {}, {}
    for split, dataset in datasets.items():
        if validation_only and split != "valid":
            continue
        for _, graph, *_ in dataset:
            prepare_model_graph(best_model, graph)
        loader = DataLoader(dataset, batch_size=settings["batch_size"], collate_fn=collate_molgraphs)
        prefix = directory / f"{split}_ordered"
        reports[split] = evaluate_loader({"device": device}, best_model, loader, prefix)
        with Path(str(prefix) + "_prediction.csv").open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if [r["smiles"] for r in rows] != [row[0] for row in dataset]:
            raise ValueError("Prediction/source order mismatch")
        predictions[split] = [[float(row[f"prob_{c}"]) for c in range(4)] for row in rows]
    shutil.copy2(selected["checkpoint"], directory / "selected_model.pt")
    write_json(directory / "reports.json", reports)
    return dict(metrics=save_phase_predictions(directory, manifest["rows"], case, predictions, validation_only),
                selection="validation_macro_f1", selected=selected, validation_trials=trials,
                training_seconds=sum(trial["training_seconds"] for trial in trials),
                device=device, environment=environment_versions())


def molecular_features(manifest, cache):
    """Cache only structure-derived features; fit imputation/selection on training later."""
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import Descriptors, rdFingerprintGenerator

    descriptors = sorted(Descriptors._descList, key=lambda item: item[0])
    identity = digest(dict(smiles=[r["smiles"] for r in manifest["rows"]],
                           rdkit=rdBase.rdkitVersion, descriptors=[name for name, _ in descriptors],
                           fingerprint="Morgan_radius2_2048_chirality_v1"))
    path = cache / f"molecular_features_{identity[:20]}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            return archive["features"], [name for name, _ in descriptors], str(path)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    features = []
    for number, row in enumerate(manifest["rows"], 1):
        molecule = Chem.MolFromSmiles(row["smiles"])
        if molecule is None:
            raise ValueError(f"Invalid SMILES: row {row['row_id']}")
        bits = np.zeros(2048, dtype=np.float64)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), bits)
        values = []
        # Several built-in descriptors call deprecated Morgan APIs internally.
        # Keep their repetitive native logs local to this feature calculation.
        with rdBase.BlockLogs():
            for _, function in descriptors:
                try:
                    values.append(float(function(molecule)))
                except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                    values.append(float("nan"))
        features.append(np.concatenate((bits, values)))
        if number % 500 == 0:
            print(f"[features] {number}/{len(manifest['rows'])}", flush=True)
    matrix, _ = rf_safe_features(features)
    cache.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.{time.time_ns()}.tmp.npz")
    np.savez_compressed(temporary, features=matrix)
    temporary.replace(path)
    return matrix, [name for name, _ in descriptors], str(path)


def run_tabular(method, manifest, case, directory, settings, cache, validation_only=False):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    x, descriptor_names, cache_path = molecular_features(manifest, cache)
    labels = ppb_classes([r["target"] for r in manifest["rows"]])
    train, valid = case["indices"]["training"], case["indices"]["valid"]
    keep = np.isfinite(x[train]).any(axis=0)
    preprocessing = Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("variance", VarianceThreshold())])
    train_x = rf_ready_matrix(preprocessing.fit_transform(x[train][:, keep]))
    valid_x = rf_ready_matrix(preprocessing.transform(x[valid][:, keep]))
    counts = np.bincount(labels[train], minlength=4)
    weights = classification_weights(counts, settings["class_weight"])
    sample_weight = None if weights is None else weights.numpy()[labels[train]]
    if method == "rf":
        grid = [dict(min_samples_leaf=leaf, max_features=fraction)
                for leaf in (1, 3) for fraction in (0.33, 1.0)]
        def create(params):
            return RandomForestClassifier(
                n_estimators=settings["trees"], random_state=case["model_seed"],
                n_jobs=settings["threads"], **params)
    else:
        from lightgbm import LGBMClassifier
        grid = [dict(num_leaves=leaves, min_child_samples=minimum)
                for leaves in (15, 31) for minimum in (10, 20)]
        def create(params):
            return LGBMClassifier(
                objective="multiclass", num_class=4, n_estimators=settings["trees"],
                learning_rate=0.05, reg_lambda=1.0, verbosity=-1, deterministic=True,
                force_col_wise=True, random_state=case["model_seed"],
                n_jobs=settings["threads"], **params)
    if "tabular_params" in settings:
        grid = [dict(settings["tabular_params"])]
    elif settings["smoke"]:
        grid = grid[:1]
    best, best_score, trials = None, -float("inf"), []
    for params in grid:
        before = time.perf_counter()
        candidate = create(params).fit(train_x, labels[train], sample_weight=sample_weight)
        score = classification_metrics(labels[valid], forest_probabilities(candidate, valid_x))["macro_f1"]
        trials.append(dict(parameters=params, validation_macro_f1=score,
                           seconds=time.perf_counter() - before))
        print(f"[{method}] {params} val_macro_f1={score:.5f}", flush=True)
        if score > best_score:
            best, best_score = candidate, score
    joblib.dump(dict(model=best, preprocessing=preprocessing, keep=keep,
                     descriptor_names=descriptor_names, feature_cache_identity=Path(cache_path).name),
                directory / "selected_model.joblib")
    splits = ("valid",) if validation_only else SPLITS
    predictions = {split: forest_probabilities(best, rf_ready_matrix(
        preprocessing.transform(x[case["indices"][split]][:, keep]))) for split in splits}
    reports = {split: classification_report(labels[case["indices"][split]], predictions[split])
               for split in splits}
    write_json(directory / "reports.json", reports)
    return dict(metrics=save_phase_predictions(directory, manifest["rows"], case, predictions, validation_only),
                selection="validation_macro_f1", selected_parameters=best.get_params(),
                training_seconds=sum(trial["seconds"] for trial in trials),
                validation_trials=trials, feature_cache=cache_path,
                class_counts=counts.tolist(), environment=environment_versions())


def save_phase_predictions(directory, rows, case, predictions, validation_only):
    """Search exports validation only; the existing exporter handles formal assessment."""
    if not validation_only:
        return save_predictions(directory, rows, case, predictions)
    if set(predictions) != {"valid"}:
        raise ValueError("Search must export validation predictions only")
    chosen = [rows[i] for i in case["indices"]["valid"]]
    labels = ppb_classes([row["target"] for row in chosen])
    records = prediction_records(predictions["valid"])
    if len(records) != len(chosen) or not records:
        raise ValueError("Search prediction count mismatch")
    with (directory / "valid_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_id", "smiles", "target", "label"] + list(records[0]))
        writer.writeheader()
        for row, label, record in zip(chosen, labels, records):
            writer.writerow(dict(row_id=row["row_id"], smiles=row["smiles"], target=row["target"], label=int(label), **record))
    return {"valid": classification_metrics(labels, predictions["valid"])}
