"""Merge class probabilities and expected grades for one recorded experiment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_config import resolve_run_context, selected_seed_numbers
from ppb_task import (
    CLASS_NAMES,
    PROBABILITY_COLUMNS,
    TARGET_SCHEMA,
    ppb_classes,
    validate_probabilities,
)

DEFAULT_SUB_TYPES = ["mol", "scaffold_tree", "fg", "brics"]
KEY_COLUMNS = ["group", "smiles", "fragment_smiles", "mask_key"]


def prediction_directory(prediction_dir, sub_type):
    return prediction_dir if sub_type == "mol" else prediction_dir / sub_type


def load_prediction_split(path, group_name):
    frame = pd.read_csv(path, keep_default_na=False)
    required = {
        "smiles",
        "label",
        "ppb",
        "pred",
        "fragment_smiles",
        "mask_key",
        "prediction_quantity",
        "target_schema",
        *PROBABILITY_COLUMNS,
    }
    if not required <= set(frame):
        raise ValueError(f"{path} is not a v4 classification prediction file")
    if (
        not (frame["target_schema"] == TARGET_SCHEMA).all()
        or not (frame["prediction_quantity"] == "expected_grade").all()
    ):
        raise ValueError("Prediction grade schema/quantity mismatch")
    matrix = validate_probabilities(frame[list(PROBABILITY_COLUMNS)].to_numpy())
    if not np.array_equal(frame["label"].to_numpy(), ppb_classes(frame["ppb"].to_numpy())):
        raise ValueError("Prediction labels differ from the raw PPB grade contract")
    if not np.allclose(matrix @ np.arange(4), frame["pred"], atol=1e-7, rtol=0):
        raise ValueError("pred must be the expected grade, not a class ID or PPB value")
    frame["group"] = group_name
    frame["mask_key"] = frame["mask_key"].astype(str)
    return frame


def load_seed_predictions(prediction_dir, graph_task_name, sub_type, seed):
    frames = []
    for group, suffix in (("training", "train"), ("valid", "val"), ("test", "test")):
        path = prediction_dir / f"{graph_task_name}_{sub_type}_{seed}_{suffix}_prediction.csv"
        frames.append(load_prediction_split(path, group))
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(KEY_COLUMNS).any():
        raise ValueError(f"Seed {seed} contains duplicate molecule/mask keys")
    return result


def merge_seed(summary, seed_frame, seed):
    columns = KEY_COLUMNS + ["label", "ppb", "pred", *PROBABILITY_COLUMNS]
    current = seed_frame[columns].copy()
    current.rename(
        columns={
            "pred": f"pred_{seed}",
            **{column: f"{column}_seed_{seed}" for column in PROBABILITY_COLUMNS},
        },
        inplace=True,
    )
    if summary is None:
        return current.sort_values(KEY_COLUMNS, ignore_index=True)
    current.rename(columns={"label": "label_check", "ppb": "ppb_check"}, inplace=True)
    merged = summary.merge(
        current, on=KEY_COLUMNS, how="outer", validate="one_to_one", indicator=True
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError(f"Seed {seed} molecule/mask keys differ")
    if not np.array_equal(merged["label"], merged["label_check"]) or not np.allclose(
        merged["ppb"], merged["ppb_check"], atol=1e-10, rtol=0
    ):
        raise ValueError(f"Seed {seed} labels differ for identical sample keys")
    return merged.drop(columns=["label_check", "ppb_check", "_merge"])


def summarize_predictions(context, seeds, sub_types):
    output = context["summary_dir"]
    output.mkdir(parents=True, exist_ok=True)
    for sub_type in sub_types:
        summary = None
        directory = prediction_directory(context["prediction_dir"], sub_type)
        for seed in seeds:
            summary = merge_seed(
                summary,
                load_seed_predictions(directory, context["graph_task_name"], sub_type, seed),
                seed,
            )
        summary["pred_mean"] = summary[[f"pred_{seed}" for seed in seeds]].mean(axis=1)
        summary["pred_std"] = summary[[f"pred_{seed}" for seed in seeds]].std(axis=1)
        for column in PROBABILITY_COLUMNS:
            values = summary[[f"{column}_seed_{seed}" for seed in seeds]]
            summary[f"{column}_mean"] = values.mean(axis=1)
            summary[f"{column}_std"] = values.std(axis=1)
        probability = validate_probabilities(
            summary[[f"{column}_mean" for column in PROBABILITY_COLUMNS]].to_numpy()
        )
        summary["pred_class"] = probability.argmax(1)
        summary["pred_name"] = [CLASS_NAMES[value] for value in summary["pred_class"]]
        summary["prob_high_mean"] = probability[:, 2:].sum(1)
        summary["prediction_quantity"] = "expected_grade"
        summary["target_schema"] = TARGET_SCHEMA
        path = output / f"{context['base_task_name']}_{sub_type}_prediction_summary.csv"
        summary.sort_values(KEY_COLUMNS).to_csv(path, index=False)
        print(f"[summary] {sub_type}: {len(summary)} rows -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--sub_types", nargs="+", choices=DEFAULT_SUB_TYPES, default=DEFAULT_SUB_TYPES
    )
    cli = parser.parse_args()
    context = resolve_run_context(cli.run_dir)
    seeds = selected_seed_numbers(context["args"], cli.seeds)
    summarize_predictions(context, seeds, cli.sub_types)


if __name__ == "__main__":
    main()
