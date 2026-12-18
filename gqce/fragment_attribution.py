"""Calculate fragment and Core+R attribution for one isolated GQCE run."""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np
from ppb_task import TARGET_SCHEMA, PROBABILITY_COLUMNS

from experiment_config import resolve_run_context, selected_seed_numbers


DEFAULT_SUB_TYPES = ["scaffold_tree", "fg", "brics"]


def molecule_prediction_lookup(result_mol):
    required = {
        "group",
        "smiles",
        "pred_mean",
        "pred_std",
        "prediction_quantity",
        "target_schema",
    }
    missing = sorted(required - set(result_mol.columns))
    if missing:
        raise ValueError("Molecule summary is missing columns: {}".format(missing))
    if (
        not (result_mol["prediction_quantity"] == "expected_grade").all()
        or not (result_mol["target_schema"] == TARGET_SCHEMA).all()
    ):
        raise ValueError("Attribution requires v4 expected-grade predictions")
    keep = ["group", "smiles", "pred_mean", "pred_std"] + [
        name
        for name in result_mol
        if (name.startswith("pred_") and name[5:].isdigit()) or name.startswith("prob_")
    ]
    lookup = result_mol[keep].copy()
    duplicated = lookup.duplicated(["group", "smiles"], keep=False)
    if duplicated.any():
        examples = lookup.loc[duplicated, ["group", "smiles"]].head(5)
        raise ValueError(
            "Molecule summary contains duplicate keys: {}".format(examples.to_dict("records"))
        )
    return lookup


def validate_summary_seeds(frame, seeds, path):
    expected = {"pred_{}".format(seed) for seed in seeds}
    actual = {
        column for column in frame.columns if column.startswith("pred_") and column[5:].isdigit()
    }
    if actual != expected:
        raise ValueError(
            "Summary seed columns do not match requested run seeds in {}: "
            "expected={}, actual={}".format(path, sorted(expected), sorted(actual))
        )


def calculate_fragment_attribution(context, seeds, sub_types):
    summary_dir = context["summary_dir"]
    output_dir = context["attribution_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    task_name = context["base_task_name"]
    mol_path = summary_dir / "{}_mol_prediction_summary.csv".format(task_name)
    if not mol_path.is_file():
        raise FileNotFoundError(
            "Molecule summary is missing; run prediction_summary.py first: {}".format(mol_path)
        )
    result_mol = pd.read_csv(mol_path)
    validate_summary_seeds(result_mol, seeds, mol_path)
    mol_lookup = molecule_prediction_lookup(result_mol).rename(
        columns={
            "pred_mean": "mol_pred_mean",
            "pred_std": "mol_pred_std",
            **{f"pred_{seed}": f"mol_pred_{seed}" for seed in seeds},
            **{name: f"mol_{name}" for name in result_mol if name.startswith("prob_")},
        }
    )

    for sub_type in sub_types:
        sub_path = summary_dir / "{}_{}_prediction_summary.csv".format(task_name, sub_type)
        if not sub_path.is_file():
            raise FileNotFoundError("Fragment summary is missing: {}".format(sub_path))
        result_sub = pd.read_csv(sub_path)
        validate_summary_seeds(result_sub, seeds, sub_path)
        result = result_sub.merge(
            mol_lookup,
            on=["group", "smiles"],
            how="left",
            sort=False,
            validate="many_to_one",
        )
        result.rename(
            columns={
                "pred_mean": "sub_pred_mean",
                "pred_std": "sub_pred_std",
            },
            inplace=True,
        )
        missing_molecule = result["mol_pred_mean"].isna()
        if missing_molecule.any():
            examples = result.loc[missing_molecule, ["group", "smiles"]].head(5)
            raise ValueError(
                "Missing molecule predictions for fragment rows: {}".format(
                    examples.to_dict("records")
                )
            )
        paired = np.column_stack(
            [result[f"mol_pred_{seed}"] - result[f"pred_{seed}"] for seed in seeds]
        )
        result["attribution"] = paired.mean(axis=1)
        result["attribution_std"] = paired.std(axis=1, ddof=1) if len(seeds) > 1 else np.nan
        for column in PROBABILITY_COLUMNS:
            changes = np.column_stack(
                [
                    result[f"mol_{column}_seed_{seed}"] - result[f"{column}_seed_{seed}"]
                    for seed in seeds
                ]
            )
            result[f"delta_{column}"] = changes.mean(axis=1)
            result[f"delta_{column}_std"] = (
                changes.std(axis=1, ddof=1) if len(seeds) > 1 else np.nan
            )
        result["delta_prob_high"] = result["delta_prob_2"] + result["delta_prob_3"]
        result["effect_quantity"] = "expected_grade_change"
        output_path = output_dir / "{}_{}_attribution_summary.csv".format(task_name, sub_type)
        result.to_csv(output_path, index=False)
        print("{} attribution -> {}".format(sub_type, output_path))
    return mol_path, result_mol


def load_core_r_predictions(context, seeds):
    core_r_dir = context["prediction_dir"] / "core_r"
    graph_task_name = context["graph_task_name"]
    frames = []
    absent_seeds = []
    for seed in seeds:
        paths = [
            core_r_dir / "{}_core_r_{}_{}_prediction.csv".format(graph_task_name, seed, split)
            for split in ("train", "valid", "test")
        ]
        existing = [path.is_file() for path in paths]
        if not any(existing):
            absent_seeds.append(seed)
            continue
        if not all(existing):
            missing = [str(path) for path, exists in zip(paths, existing) if not exists]
            raise FileNotFoundError("Core+R seed {} is incomplete: {}".format(seed, missing))
        for split, path in zip(("train", "valid", "test"), paths):
            frame = pd.read_csv(path)
            frame["seed"] = seed
            frame["split"] = split
            frames.append(frame)

    if not frames:
        print("No Core+R predictions found; Core+R attribution skipped.")
        return None
    if absent_seeds:
        raise FileNotFoundError(
            "Core+R predictions exist but requested seeds are missing: {}".format(absent_seeds)
        )
    return pd.concat(frames, ignore_index=True)


def calculate_core_r_attribution(context, seeds, result_mol):
    core_r_frame = load_core_r_predictions(context, seeds)
    if core_r_frame is None:
        return
    task_name = context["base_task_name"]
    output_dir = context["attribution_dir"]
    lookup = molecule_prediction_lookup(result_mol)
    parts = []
    for seed in seeds:
        part = lookup[
            ["group", "smiles", f"pred_{seed}"]
            + [f"{column}_seed_{seed}" for column in PROBABILITY_COLUMNS]
        ].copy()
        part.rename(
            columns={
                f"pred_{seed}": "mol_pred",
                **{f"{column}_seed_{seed}": f"mol_{column}" for column in PROBABILITY_COLUMNS},
            },
            inplace=True,
        )
        part["seed"] = seed
        parts.append(part)
    mol_lookup = pd.concat(parts, ignore_index=True)
    mol_lookup["split"] = mol_lookup["group"].map(
        {"training": "train", "valid": "valid", "test": "test"}
    )
    if mol_lookup["split"].isna().any():
        unknown = sorted(mol_lookup.loc[mol_lookup["split"].isna(), "group"].unique())
        raise ValueError("Unknown molecule-summary groups: {}".format(unknown))
    mol_lookup = mol_lookup.drop(columns="group")
    core_r_frame = core_r_frame.merge(
        mol_lookup,
        on=["split", "smiles", "seed"],
        how="left",
        sort=False,
        validate="many_to_one",
    )
    missing_molecule = core_r_frame["mol_pred"].isna()
    if missing_molecule.any():
        examples = core_r_frame.loc[missing_molecule, ["split", "smiles"]].head(5)
        raise ValueError(
            "Missing molecule predictions for Core+R rows: {}".format(examples.to_dict("records"))
        )
    core_r_frame["attribution"] = core_r_frame["mol_pred"] - core_r_frame["pred"]
    for column in PROBABILITY_COLUMNS:
        core_r_frame[f"delta_{column}"] = core_r_frame[f"mol_{column}"] - core_r_frame[column]
    group_columns = ["smiles", "core_id", "core_smiles", "site", "r_smiles", "split"]
    summary = (
        core_r_frame.groupby(group_columns)
        .agg(
            {
                "pred": ["mean", "std"],
                "mol_pred": "mean",
                "attribution": ["mean", "std"],
                "r_atom_count": "first",
                "core_atom_count": "first",
            }
        )
        .reset_index()
    )
    summary.columns = [
        "smiles",
        "core_id",
        "core_smiles",
        "site",
        "r_smiles",
        "split",
        "core_r_pred_mean",
        "core_r_pred_std",
        "mol_pred",
        "attribution_mean",
        "attribution_std",
        "r_atom_count",
        "core_atom_count",
    ]
    probability_changes = (
        core_r_frame.groupby(group_columns)[[f"delta_{column}" for column in PROBABILITY_COLUMNS]]
        .agg(["mean", "std"])
        .reset_index()
    )
    probability_changes.columns = [
        name if statistic == "" else f"{name}_{statistic}"
        for name, statistic in probability_changes.columns
    ]
    summary = summary.merge(probability_changes, on=group_columns, validate="one_to_one")
    summary["effect_quantity"] = "expected_grade_change"
    output_path = output_dir / "{}_core_r_attribution_summary.csv".format(task_name)
    summary.to_csv(output_path, index=False)
    print("Core+R attribution -> {}".format(output_path))

    core_stats = (
        summary.groupby("core_smiles")
        .agg({"attribution_mean": ["mean", "std", "count"]})
        .reset_index()
    )
    core_stats.columns = ["core_smiles", "attr_mean", "attr_std", "count"]
    core_stats.sort_values("count", ascending=False, inplace=True)
    stats_path = output_dir / "{}_core_stats.csv".format(task_name)
    core_stats.to_csv(stats_path, index=False)
    print("Core statistics -> {}".format(stats_path))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Calculate attribution for one exact recorded run."
    )
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--sub_types",
        nargs="+",
        default=DEFAULT_SUB_TYPES,
        choices=DEFAULT_SUB_TYPES,
    )
    return parser.parse_args()


def main():
    cli = parse_args()
    context = resolve_run_context(cli.run_dir)
    seeds = selected_seed_numbers(context["args"], cli.seeds)
    print("Run ID: {}".format(context["run_id"]))
    _, molecule_summary = calculate_fragment_attribution(context, seeds, cli.sub_types)
    calculate_core_r_attribution(context, seeds, molecule_summary)
    print("Attribution calculation complete: {}".format(context["attribution_dir"]))


if __name__ == "__main__":
    main()
