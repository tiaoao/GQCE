"""Stable experiment identities and project-relative artifact paths.

Only configuration values that can affect training, model outputs, or the
meaning of an experiment participate in the run digest.  Human-readable
tokens make directories easy to inspect, while the digest prevents two
different configurations from silently sharing checkpoints.
"""

import hashlib
import json
import os
import re
from pathlib import Path

from model_schema import MODEL_VERSION, RUN_PREFIX


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ABLATION_VARIANTS = {
    "classical": {"local_operator": None},
    "quantum": {"local_operator": "quantum"},
    "dephased": {"local_operator": "dephased"},
    "identity": {"local_operator": "identity"},
}


def ablation_variant_settings(variant):
    """Return a copy of the validated operator settings."""
    try:
        return dict(ABLATION_VARIANTS[variant])
    except KeyError as error:
        raise ValueError(
            "Unknown ablation variant {!r}; expected one of {}".format(
                variant, ", ".join(ABLATION_VARIANTS)
            )
        ) from error


RUN_ID_KEYS = (
    "model_version",
    "graph_data_tag",
    "task_name",
    "data_name",
    "split_type",
    "times",
    "num_epochs",
    "min_train_epochs",
    "patience",
    "batch_size",
    "device",
    "head_type",
    "class_weight",
    "optimizer",
    "weight_decay",
    "weight_decay_policy",
    "evaluate_test",
    "target_contract",
    "selection_metric",
    "in_feats",
    "rgcn_hidden_feats",
    "rgcn_drop_out",
    "loop",
    "ablation_variant",
    "local_operator",
    "head_hidden_feats",
    "head_dropout",
    "atom_hidden_feats",
    "node_out_feats",
    "bond_hidden_feats",
    "local_qmp_excitations",
    "local_qmp_layers",
    "local_qmp_dropout",
    "local_qmp_min_patch_nodes",
    "local_qmp_max_patch_nodes",
    "trainable_schedule",
    "patch_batch_size",
    "patch_matrix_budget_mb",
    "local_qmp_hamiltonian",
    "patch_radius",
    "max_configurations",
    "coherence_readout",
    "message_passing_rounds",
    "local_qmp_patch_strategy",
    "loss_type",
    "lr",
    "staged_lr",
    "lr_stage_levels",
    "lr_stage_patience",
    "lr_min_delta",
    "seed_schedule",
    "benchmark_identity",
    "dataset_sha256",
    "implementation_sha256",
)


def _json_value(value):
    """Convert common scientific-Python values to stable JSON values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def normalized_run_config(args):
    """Return the canonical subset used to identify one experiment."""
    config = {key: _json_value(args.get(key)) for key in RUN_ID_KEYS}
    if args.get("ablation_variant") == "classical":
        ignored = {key for key in config if key.startswith("local_qmp_")}
        ignored.update(
            (
                "atom_hidden_feats",
                "node_out_feats",
                "bond_hidden_feats",
                "trainable_schedule",
                "patch_batch_size",
                "patch_matrix_budget_mb",
                "patch_radius",
                "max_configurations",
                "coherence_readout",
                "message_passing_rounds",
            )
        )
    else:
        ignored = {"rgcn_hidden_feats", "rgcn_drop_out", "loop"}
    return {key: value for key, value in config.items() if key not in ignored}


def _safe_component(value):
    component = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-._")
    return component or "unnamed"


def build_run_id(args):
    """Build a readable identifier plus a digest of the complete config."""
    config = normalized_run_config(args)
    payload = json.dumps(config, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    digest = hashlib.sha256(payload).hexdigest()[:12]

    hidden = config.get("rgcn_hidden_feats") or []
    hidden_tag = "x".join(str(value) for value in hidden) or "none"
    encoder_tag = (
        "rgcn" + hidden_tag
        if config.get("ablation_variant") == "classical"
        else "rbs{}x{}-t{}".format(
            config.get("atom_hidden_feats"),
            config.get("node_out_feats"),
            config.get("message_passing_rounds"),
        )
    )
    prefix = "{}-{}-{}-{}-{}-k{}l{}".format(
        RUN_PREFIX,
        _safe_component(config.get("split_type")),
        _safe_component(config.get("ablation_variant")),
        _safe_component(config.get("head_type")),
        encoder_tag,
        config.get("local_qmp_excitations"),
        config.get("local_qmp_layers"),
    )
    return "{}-{}".format(prefix[:140].rstrip("-"), digest)


def experiment_directories(args):
    """Return isolated model, result and prediction directories."""
    run_id = build_run_id(args)
    task_component = _safe_component(args.get("task_name"))
    relative = Path("gqce_runs") / task_component / run_id
    return {
        "run_id": run_id,
        "model_dir": str(PROJECT_ROOT / "model" / relative),
        "result_dir": str(PROJECT_ROOT / "result" / relative),
        "prediction_dir": str(PROJECT_ROOT / "prediction" / relative),
    }


def write_run_config(args, directories):
    """Atomically save the complete resolved configuration with artifacts."""
    payload = {
        "format_version": 3,
        "run_id": directories["run_id"],
        "project_root": str(PROJECT_ROOT),
        "model_dir": directories["model_dir"],
        "result_dir": directories["result_dir"],
        "prediction_dir": directories["prediction_dir"],
        "identity_config": normalized_run_config(args),
        "resolved_args": _json_value(args),
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    for key in ("model_dir", "result_dir", "prediction_dir"):
        directory = directories[key]
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, "run_config.json")
        temporary_path = path + ".tmp"
        with open(temporary_path, "w", encoding="utf-8") as file:
            file.write(serialized)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)


def load_run_config(run_dir):
    """Load and validate the configuration saved beside a model run."""
    run_dir = Path(run_dir).resolve()
    path = run_dir / "run_config.json"
    if not path.is_file():
        raise FileNotFoundError("Run configuration does not exist: {}".format(path))
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if payload.get("format_version") != 3:
        raise ValueError(
            "Unsupported run_config format in {}: {}".format(path, payload.get("format_version"))
        )
    resolved_args = payload.get("resolved_args")
    if not isinstance(resolved_args, dict):
        raise ValueError("run_config.json has no resolved_args mapping: {}".format(path))
    if resolved_args.get("model_version") != MODEL_VERSION:
        raise ValueError(
            f"Legacy model configuration {resolved_args.get('model_version')!r}; "
            f"current implementation requires {MODEL_VERSION}. "
            "Use the matching implementation for old checkpoints; saved reports remain readable."
        )
    expected_identity = normalized_run_config(resolved_args)
    if payload.get("identity_config") != expected_identity:
        raise ValueError("Run identity_config does not match resolved_args: {}".format(path))
    computed_run_id = build_run_id(resolved_args)
    if payload.get("run_id") != computed_run_id:
        raise ValueError(
            "Run configuration digest mismatch in {}: saved={}, computed={}".format(
                path, payload.get("run_id"), computed_run_id
            )
        )
    return payload


def best_checkpoint_path(run_dir, task_name, seed_number):
    """Return the expected one-based seed checkpoint and require it to exist."""
    seed_number = int(seed_number)
    if seed_number < 1:
        raise ValueError("seed_number must be one-based and positive")
    path = Path(run_dir).resolve() / "{}_{}_early_stop.pth".format(task_name, seed_number)
    if not path.is_file():
        raise FileNotFoundError(
            "Best checkpoint does not exist for seed {}: {}".format(seed_number, path)
        )
    return str(path)


def resolve_run_context(run_dir):
    """Resolve and validate all paths/names belonging to one model run."""
    payload = load_run_config(run_dir)
    args = payload["resolved_args"]
    directories = experiment_directories(args)
    if directories["run_id"] != payload["run_id"]:
        raise ValueError("Saved run_id does not match resolved configuration")

    supplied_run_dir = Path(run_dir).resolve()
    expected_run_dir = Path(directories["model_dir"]).resolve()
    if supplied_run_dir != expected_run_dir:
        raise ValueError(
            "run_dir must be the recorded model directory: {}".format(expected_run_dir)
        )

    graph_task_name = args["data_name"]
    base_task_name = args.get("base_task_name")
    if not base_task_name:
        data_tag = args.get("graph_data_tag")
        suffix = "_{}".format(data_tag) if data_tag else ""
        base_task_name = (
            graph_task_name[: -len(suffix)]
            if suffix and graph_task_name.endswith(suffix)
            else graph_task_name
        )

    prediction_dir = Path(directories["prediction_dir"])
    return {
        "payload": payload,
        "args": args,
        "run_id": payload["run_id"],
        "run_dir": expected_run_dir,
        "base_task_name": base_task_name,
        "graph_task_name": graph_task_name,
        "graph_source_name": graph_task_name
        + ("_scaffold" if args["split_type"] == "scaffold" else ""),
        "model_dir": expected_run_dir,
        "result_dir": Path(directories["result_dir"]),
        "prediction_dir": prediction_dir,
        "summary_dir": prediction_dir / "summary",
        "attribution_dir": prediction_dir / "attribution",
        "graph_data_dir": PROJECT_ROOT / "data" / "graph_data",
    }


def selected_seed_numbers(run_args, requested=None):
    """Validate one-based seed numbers, defaulting to every recorded run."""
    seeds = (
        list(requested)
        if requested is not None
        else list(range(1, int(run_args.get("times", 1)) + 1))
    )
    if not seeds:
        raise ValueError("At least one seed number is required")
    if any(int(seed) != seed or int(seed) < 1 for seed in seeds):
        raise ValueError("Seed numbers must be one-based positive integers")
    seeds = [int(seed) for seed in seeds]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed numbers contain duplicates")
    return seeds
