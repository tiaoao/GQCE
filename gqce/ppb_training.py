"""Train PPB grade models; select checkpoints only by validation Macro-F1."""

import gc
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import build_data
from experiment_config import (
    PROJECT_ROOT,
    ablation_variant_settings,
    experiment_directories,
    write_run_config,
)
from graph_utils import collate_molgraphs, set_random_seed
from inference import evaluate_loader, graph_forward
from model_schema import MODEL_VERSION, GRAPH_DATA_TAG
from ppb_task import HEAD_TYPES, METRIC_NAMES, label_contract, ppb_classes
from model_factory import build_model_from_run_args
import training_defaults as defaults


def classification_weights(counts, mode, device="cpu"):
    """Training-split weights only; sqrt inverse frequency is the main recipe."""
    if mode not in defaults.CLASS_WEIGHTS:
        raise ValueError(f"Unknown class weighting: {mode}")
    if mode == "none":
        return None
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (4,) or not np.isfinite(counts).all() or np.any(counts <= 0):
        raise ValueError("Class weighting requires four positive training counts")
    values = counts.sum() / (4 * counts)
    if mode == "sqrt_balanced":
        values = np.sqrt(values)
    return torch.tensor(values, device=device, dtype=torch.float32)


def build_optimizer(model, lr, weight_decay):
    """Decay Linear weights only; never bias the circuit schedule toward zero."""
    decay_ids = {
        id(module.weight) for module in model.modules() if isinstance(module, torch.nn.Linear)
    }
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decay if id(parameter) in decay_ids else no_decay).append(parameter)
    return torch.optim.AdamW(
        [dict(params=decay, weight_decay=weight_decay), dict(params=no_decay, weight_decay=0.0)],
        lr=lr,
    )


def _parameter_count(module):
    return 0 if module is None else sum(p.numel() for p in module.parameters() if p.requires_grad)


def model_parameter_counts(model):
    return dict(
        total=_parameter_count(model),
        atom_encoder=_parameter_count(getattr(model, "atom_encoder", None)),
        rgcn=_parameter_count(getattr(model, "rgcn_gnn_layers", None)),
        readout=_parameter_count(model.readout),
        local_qmp=_parameter_count(model.local_qmp),
        node_updates=_parameter_count(getattr(model, "node_updates", None)),
        prediction_head=_parameter_count(model.classical_head),
    )


def patch_coverage(model, datasets):
    if model.local_qmp is None:
        return {}
    report = {}
    for split, dataset in datasets.items():
        totals = dict(
            roots=0,
            infeasible_roots=0,
            one_dimensional_roots=0,
            max_dimension=0,
            patch_sizes={},
        )
        for _, graph, *_ in dataset:
            item = model.local_qmp.patch_statistics(graph, graph.edata["edge"])
            for field in ("roots", "infeasible_roots", "one_dimensional_roots"):
                totals[field] += item[field]
            totals["max_dimension"] = max(totals["max_dimension"], item["max_dimension"])
            for size, count in item["patch_sizes"].items():
                totals["patch_sizes"][size] = totals["patch_sizes"].get(size, 0) + count
        if totals["max_dimension"] > model.local_qmp.max_configurations:
            raise ValueError(
                f"{split} needs {totals['max_dimension']} configurations; reduce patch size/k "
                "or explicitly increase --max_configurations"
            )
        report[split] = totals
    return report


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def capture_rng_state():
    state = dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
    )
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def load_checkpoint(model, path, args):
    checkpoint = torch.load(path, map_location=args["device"], weights_only=False)
    if (
        checkpoint.get("model_version") != MODEL_VERSION
        or checkpoint.get("target_contract") != label_contract()
        or checkpoint.get("head_type") != args["head_type"]
    ):
        raise ValueError("Checkpoint model/head/PPB grade contract is incompatible")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return checkpoint


def train_epoch(args, model, loader, optimizer, class_weights):
    model.train()
    total, count = 0.0, 0
    for _, graph, ppb, _, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = graph_forward(model, graph, args["device"], return_logits=True)
        loss = model.classical_head.loss(logits, ppb.to(args["device"]), class_weights)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(ppb)
        count += len(ppb)
    return total / count


def write_multiseed_summary(runs, directory):
    from scipy.stats import t

    rows = [
        dict(
            run_number=run["run_number"],
            seed=run["seed"],
            best_epoch=run["best_epoch"],
            split=split,
            **run["metrics"][split],
        )
        for run in runs
        for split in run["metrics"]
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(Path(directory) / "seed_metrics.csv", index=False)
    summary = []
    for split in dict.fromkeys(frame["split"]):
        selected = frame[frame["split"] == split]
        for metric in METRIC_NAMES:
            values = selected[metric].to_numpy(dtype=float)
            mean = float(values.mean())
            sd = float(values.std(ddof=1)) if len(values) > 1 else np.nan
            margin = (
                float(t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values)))
                if len(values) > 1
                else np.nan
            )
            summary.append(
                dict(
                    split=split,
                    metric=metric,
                    n=len(values),
                    mean=mean,
                    sample_sd=sd,
                    ci95_low=mean - margin,
                    ci95_high=mean + margin,
                )
            )
    pd.DataFrame(summary).to_csv(Path(directory) / "metrics_summary.csv", index=False)


def train_classifier(
    times,
    task_name,
    split_type="random",
    num_epochs=400,
    patience=20,
    batch_size=defaults.BATCH_SIZE,
    variant="quantum",
    head_type="softmax",
    class_weight=defaults.CLASS_WEIGHT,
    resume=False,
    staged_lr=None,
    lr_stage_patience=defaults.LR_STAGE_PATIENCE,
    lr_min_delta=1e-4,
    lr_stages=None,
    excitations=defaults.EXCITATIONS,
    qmp_layers=defaults.CIRCUIT_LAYERS,
    min_patch_nodes=6,
    max_patch_nodes=10,
    patch_batch_size=defaults.PATCH_BATCH_SIZE,
    fixed_schedule=False,
    device="auto",
    benchmark_manifest=None,
    benchmark_case=None,
    benchmark_execution_id=None,
    patch_radius=defaults.PATCH_RADIUS,
    max_configurations=defaults.MAX_CONFIGURATIONS,
    coherence_readout=True,
    atom_hidden_feats=defaults.ATOM_WIDTH,
    node_out_feats=defaults.NODE_WIDTH,
    bond_hidden_feats=defaults.BOND_WIDTH,
    head_hidden_feats=defaults.HEAD_WIDTH,
    local_qmp_dropout=defaults.LOCAL_DROPOUT,
    head_dropout=defaults.HEAD_DROPOUT,
    weight_decay=defaults.WEIGHT_DECAY,
    patch_matrix_budget_mb=defaults.PATCH_MATRIX_BUDGET_MB,
    seed=2022,
    evaluate_test=True,
    epoch_budget=None,
    min_train_epochs=0,
    message_passing_rounds=defaults.MESSAGE_PASSING_ROUNDS,
):
    """Train or pause at a cumulative budget without changing the run identity.

    ``num_epochs`` is always the full training horizon. A smaller ``epoch_budget``
    pauses at the latest state; ``resume='auto'`` continues it if present. Only
    terminal runs export best-checkpoint predictions and seed summaries.
    """
    if resume not in (False, True, "auto"):
        raise ValueError("resume must be boolean or 'auto'")
    if epoch_budget is not None and (
        type(epoch_budget) is not int or not 1 <= epoch_budget <= num_epochs or times != 1
    ):
        raise ValueError("epoch_budget requires times=1 and 1 <= budget <= num_epochs")
    if type(min_train_epochs) is not int or not 0 <= min_train_epochs <= num_epochs:
        raise ValueError("min_train_epochs must be an integer in [0, num_epochs]")
    stop_at = num_epochs if epoch_budget is None else epoch_budget
    for name, value in (
        ("times", times),
        ("num_epochs", num_epochs),
        ("patience", patience),
        ("batch_size", batch_size),
        ("lr_stage_patience", lr_stage_patience),
        ("qmp_layers", qmp_layers),
        ("message_passing_rounds", message_passing_rounds),
        ("patch_batch_size", patch_batch_size),
        ("patch_matrix_budget_mb", patch_matrix_budget_mb),
        ("atom_hidden_feats", atom_hidden_feats),
        ("node_out_feats", node_out_feats),
        ("bond_hidden_feats", bond_hidden_feats),
        ("head_hidden_feats", head_hidden_feats),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if split_type not in ("random", "scaffold") or head_type not in HEAD_TYPES:
        raise ValueError("Invalid split or prediction head")
    if class_weight not in defaults.CLASS_WEIGHTS:
        raise ValueError(f"class_weight must be one of {defaults.CLASS_WEIGHTS}")
    if type(seed) is not int or not 0 <= seed < 2**32 - 10 * times:
        raise ValueError("seed must define a valid uint32 seed schedule")
    if not isinstance(evaluate_test, bool):
        raise TypeError("evaluate_test must be boolean")
    if not np.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    for value in (local_qmp_dropout, head_dropout):
        if not np.isfinite(value) or not 0 <= value < 1:
            raise ValueError("Dropout must be finite and in [0, 1)")
    if not np.isfinite(lr_min_delta) or lr_min_delta < 0:
        raise ValueError("lr_min_delta must be finite and nonnegative")
    if type(excitations) is not int or not 1 <= excitations <= 4:
        raise ValueError("excitations must be an integer in [1,4]")
    if not 1 <= min_patch_nodes <= max_patch_nodes <= 10:
        raise ValueError("require 1 <= min_patch_nodes <= max_patch_nodes <= 10")
    if (
        type(patch_radius) is not int
        or patch_radius < 1
        or type(max_configurations) is not int
        or max_configurations < 1
    ):
        raise ValueError("Patch radius and configuration budget must be positive integers")
    if bool(benchmark_manifest) != bool(benchmark_case) or (benchmark_manifest and times != 1):
        raise ValueError("A benchmark requires one paired manifest/case and times=1")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    levels = [float(value) for value in (lr_stages or defaults.LR_STAGES)]
    if not all(np.isfinite(value) and value > 0 for value in levels) or any(
        b >= a for a, b in zip(levels, levels[1:])
    ):
        raise ValueError("Learning rates must be finite, positive and strictly descending")
    staged_lr = True if staged_lr is None else bool(staged_lr)
    if lr_stages is not None and not staged_lr:
        raise ValueError("Explicit lr_stages requires staged_lr")
    graph_task = f"{task_name}_{GRAPH_DATA_TAG}"
    suffix = "_scaffold" if split_type == "scaffold" else ""
    source = PROJECT_ROOT / "data" / "graph_data"
    args = dict(
        model_version=MODEL_VERSION,
        graph_data_tag=GRAPH_DATA_TAG,
        target_contract=label_contract(),
        head_type=head_type,
        class_weight=class_weight,
        selection_metric="macro_f1",
        device=device,
        times=times,
        num_epochs=num_epochs,
        min_train_epochs=min_train_epochs,
        patience=patience,
        batch_size=batch_size,
        split_type=split_type,
        base_task_name=task_name,
        task_name=graph_task,
        data_name=graph_task,
        bin_path=str(source / (graph_task + suffix + ".bin")),
        group_path=str(source / (graph_task + suffix + "_group.csv")),
        node_data_field="node",
        edge_data_field="edge",
        substructure_mask="smask",
        ablation_variant=variant,
        local_operator=ablation_variant_settings(variant)["local_operator"],
        in_feats=40,
        rgcn_hidden_feats=[64, 64, 128],
        rgcn_drop_out=0.1,
        loop=True,
        atom_hidden_feats=atom_hidden_feats,
        node_out_feats=node_out_feats,
        bond_hidden_feats=bond_hidden_feats,
        head_hidden_feats=head_hidden_feats,
        head_dropout=head_dropout,
        local_qmp_excitations=excitations,
        local_qmp_layers=qmp_layers,
        message_passing_rounds=message_passing_rounds,
        node_update=(
            "rgcn_layer_residual"
            if variant == "classical"
            else "round_specific_gated_residual_post_layernorm"
        ),
        shared_quantum_encoder=variant != "classical",
        local_qmp_dropout=local_qmp_dropout,
        local_qmp_min_patch_nodes=min_patch_nodes,
        local_qmp_max_patch_nodes=max_patch_nodes,
        trainable_schedule=not fixed_schedule,
        patch_batch_size=patch_batch_size,
        patch_matrix_budget_mb=patch_matrix_budget_mb,
        patch_radius=patch_radius,
        max_configurations=max_configurations,
        coherence_readout=coherence_readout,
        local_qmp_hamiltonian="exact_atomic_rbs_and_whole_bond_exponential",
        local_qmp_patch_strategy="complete_shells_full_first_hop",
        loss_type={
            "ordinal": "cumulative_bce",
            "softmax": "cross_entropy",
            "regression_bins": "logit_smooth_l1_then_bins",
        }[head_type],
        lr=levels[0],
        staged_lr=staged_lr,
        lr_stage_levels=levels,
        lr_stage_patience=lr_stage_patience,
        lr_min_delta=lr_min_delta,
        seed_schedule=[seed + i * 10 for i in range(times)],
        optimizer="AdamW",
        weight_decay=weight_decay,
        weight_decay_policy="linear_weights_only",
        evaluate_test=evaluate_test,
    )
    from benchmark_data import file_digest

    args["dataset_sha256"] = {name: file_digest(args[name]) for name in ("bin_path", "group_path")}
    source_names = (
        "ppb_training.py",
        "training_defaults.py",
        "gqce_model.py",
        "fixed_excitation.py",
        "local_quantum_encoder.py",
        "prediction_head.py",
        "inference.py",
        "graph_utils.py",
        "experiment_config.py",
        "model_factory.py",
        "model_schema.py",
        "ppb_task.py",
        "build_data.py",
    )
    args["implementation_sha256"] = {
        name: file_digest(Path(__file__).parent / name) for name in source_names
    }
    train, valid, test, _ = build_data.load_graph_from_csv_bin_for_splited(
        bin_path=args["bin_path"], group_path=args["group_path"]
    )
    if benchmark_manifest:
        from benchmark_data import load_manifest, select_graph_sets

        manifest, case = load_manifest(benchmark_manifest, benchmark_case)
        if manifest["task_name"] != task_name or manifest["split_type"] != split_type:
            raise ValueError("Benchmark task/split mismatch")
        if (
            args["dataset_sha256"]["bin_path"] != manifest["sources"]["bin_sha256"]
            or args["dataset_sha256"]["group_path"] != manifest["sources"]["group_sha256"]
        ):
            raise ValueError("Benchmark graph source changed")
        train, valid, test = select_graph_sets(manifest, case, (train, valid, test))
        args["seed_schedule"] = [case["model_seed"]]
        args["benchmark_identity"] = dict(
            manifest_id=manifest["manifest_id"],
            execution_id=benchmark_execution_id,
            **case,
        )
    datasets = dict(training=train, valid=valid, test=test)
    for name, dataset in datasets.items():
        if not dataset:
            raise ValueError(f"Empty {name} split")
        for _, graph, *_ in dataset:
            if set(graph.edata) != {"edge"}:
                raise ValueError("Rebuild legacy graph data using real bonds")
    args["class_counts"] = {
        name: np.bincount(ppb_classes([float(row[2]) for row in rows]), minlength=4).tolist()
        for name, rows in datasets.items()
    }
    weights = classification_weights(args["class_counts"]["training"], class_weight, device)
    args["class_weights"] = None if weights is None else weights.cpu().tolist()
    directories = experiment_directories(args)
    args.update(directories)
    runs, progress, parameter_counts = [], [], None
    for run_number, seed in enumerate(args["seed_schedule"], 1):
        set_random_seed(seed)
        model = build_model_from_run_args(args).to(device)
        if parameter_counts is None:
            parameter_counts = model_parameter_counts(model)
            args["parameter_counts"] = parameter_counts
            args["patch_coverage"] = patch_coverage(model, datasets)
            if model.local_qmp is not None:
                sizes = {
                    int(size)
                    for item in args["patch_coverage"].values()
                    for size in item["patch_sizes"]
                }
                reference = next(model.parameters())
                for size in sizes:
                    if 2 * size >= excitations:
                        model.local_qmp._basis(size, reference)
            write_run_config(args, directories)
        optimizer = build_optimizer(model, levels[0], weight_decay)
        generator = torch.Generator()
        loaders = {
            name: DataLoader(
                rows, batch_size=batch_size, shuffle=False, collate_fn=collate_molgraphs
            )
            for name, rows in datasets.items()
        }
        train_loader = DataLoader(
            train,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=collate_molgraphs,
        )
        best_path = Path(args["model_dir"]) / f"{graph_task}_{run_number}_early_stop.pth"
        latest_path = Path(args["model_dir"]) / f"{graph_task}_{run_number}_latest.pth"
        best, best_epoch, waiting, stage, start, history = -float("inf"), 0, 0, 0, 1, []
        latest = None
        if resume is True or (resume == "auto" and latest_path.is_file()):
            if not latest_path.is_file():
                raise FileNotFoundError(f"No resume state: {latest_path}")
            latest = load_checkpoint(model, latest_path, args)
            if latest.get("run_id") != args["run_id"]:
                raise ValueError("Resume experiment identity mismatch")
            if latest.get("complete"):
                runs.append(latest["run_result"])
                progress.append(
                    dict(
                        epoch=latest["epoch"],
                        history=latest["history"],
                        complete=True,
                        best=latest["best"],
                        best_epoch=latest["best_epoch"],
                        stop_reason=latest.get("stop_reason", "complete"),
                    )
                )
                continue
            optimizer.load_state_dict(latest["optimizer_state_dict"])
            restore_rng_state(latest["rng_state"])
            best, best_epoch, waiting, stage = (
                latest[key] for key in ("best", "best_epoch", "waiting", "stage")
            )
            start, history = latest["epoch"] + 1, latest["history"]
        print(
            f"[run] {args['run_id']} seed={seed} | head={head_type} "
            f"| T={message_passing_rounds if model.local_qmp is not None else 'n/a'} "
            f"| classes={args['class_counts']}"
        )
        pending_epochs = (
            ()
            if latest is not None and latest.get("stop_reason") in ("early_stop", "max_epochs")
            else range(start, stop_at + 1)
        )
        for epoch in pending_epochs:
            epoch_started = time.perf_counter()
            generator.manual_seed(seed + epoch)
            loss = train_epoch(args, model, train_loader, optimizer, weights)
            validation = evaluate_loader(args, model, loaders["valid"])
            score = validation["metrics"]["macro_f1"]
            improved = score > best + lr_min_delta
            metadata = dict(
                model_version=MODEL_VERSION,
                target_contract=label_contract(),
                head_type=head_type,
                run_id=args["run_id"],
                epoch=epoch,
                model_state_dict=model.state_dict(),
            )
            if improved:
                best, best_epoch, waiting = score, epoch, 0
                atomic_save(dict(metadata, validation=validation), best_path)
            else:
                waiting += 1
            history.append(
                dict(
                    epoch=epoch,
                    train_loss=loss,
                    val_loss=validation["loss"],
                    lr=optimizer.param_groups[0]["lr"],
                    **validation["metrics"],
                )
            )
            pd.DataFrame(history).to_csv(
                Path(args["result_dir"]) / f"seed_{run_number}_history.csv", index=False
            )
            if staged_lr and waiting >= lr_stage_patience and stage + 1 < len(levels):
                stage += 1
                waiting = 0
                for group in optimizer.param_groups:
                    group["lr"] = levels[stage]
            stop_reason = (
                "max_epochs"
                if epoch == num_epochs
                else "early_stop"
                if epoch >= min_train_epochs and waiting >= patience
                else "budget_pause"
            )
            latest = dict(
                metadata,
                optimizer_state_dict=optimizer.state_dict(),
                rng_state=capture_rng_state(),
                best=best,
                best_epoch=best_epoch,
                waiting=waiting,
                stage=stage,
                history=history,
                complete=False,
                stop_reason=stop_reason,
            )
            atomic_save(latest, latest_path)
            print(
                f"[epoch {epoch}] loss={loss:.5f} val_macro_f1={score:.5f} best={best:.5f} "
                f"lr={history[-1]['lr']:.6g} epoch_seconds={time.perf_counter() - epoch_started:.2f}",
                flush=True,
            )
            if stop_reason == "early_stop":
                break
        terminal = latest["stop_reason"] != "budget_pause"
        progress.append(
            dict(
                epoch=latest["epoch"],
                history=history,
                complete=terminal,
                best=best,
                best_epoch=best_epoch,
                stop_reason=latest["stop_reason"],
            )
        )
        if not terminal:
            # Do not restore the best epoch: promotion must use the most recent
            # optimizer/model/RNG state, including the current LR stage.
            del model, optimizer, loaders, train_loader, latest
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        # Isolate latest tensors before restoring the best model: state_dict
        # tensors otherwise alias model storage and would silently change here.
        latest = torch.load(latest_path, map_location="cpu", weights_only=False)
        load_checkpoint(model, best_path, args)
        reports = {}
        for split, loader in loaders.items():
            if split == "test" and not evaluate_test:
                continue
            suffix_name = dict(training="train", valid="val", test="test")[split]
            prefix = Path(args["prediction_dir"]) / f"{graph_task}_mol_{run_number}_{suffix_name}"
            reports[split] = evaluate_loader(args, model, loader, out_path=prefix)
        result = dict(
            run_number=run_number,
            seed=seed,
            best_epoch=best_epoch,
            metrics={name: report["metrics"] for name, report in reports.items()},
        )
        from benchmark_data import write_json

        write_json(Path(args["result_dir"]) / f"seed_{run_number}_reports.json", reports)
        pd.DataFrame(history).to_csv(
            Path(args["result_dir"]) / f"seed_{run_number}_history.csv", index=False
        )
        atomic_save(dict(latest, complete=True, run_result=result), latest_path)
        runs.append(result)
        del model, optimizer, loaders, train_loader, latest
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if len(runs) == times:
        write_multiseed_summary(runs, args["result_dir"])
    return dict(
        runs=runs,
        progress=progress,
        directories=directories,
        parameter_counts=parameter_counts,
        target_contract=label_contract(),
    )
