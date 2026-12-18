"""External baselines with one prediction/metric contract. Imports are lazy."""

import csv
from pathlib import Path

from benchmark_data import SPLITS
from ppb_task import (
    classification_metrics,
    ppb_classes,
    prediction_records,
    label_contract,
)


def rf_safe_features(features):
    """Treat non-finite/out-of-float32-range descriptors as missing, not clipped.

    sklearn forests cast inputs to float32. A finite float64 descriptor can
    overflow in that cast. This fixed numerical rule uses no labels or fitted
    thresholds; subsequent imputation must still be fitted on training only.
    """
    import numpy as np

    values = np.asarray(features, dtype=np.float64).copy()
    invalid = ~np.isfinite(values) | (np.abs(values) > np.finfo(np.float32).max)
    values[invalid] = np.nan
    return values, invalid


def rf_ready_matrix(features):
    """Validate after preprocessing, before sklearn's implicit float32 cast."""
    import numpy as np

    values, invalid = rf_safe_features(features)
    if invalid.any():
        raise ValueError("RF preprocessing left missing or out-of-float32-range values")
    return values.astype(np.float32)


def save_predictions(directory, rows, case, predictions):
    """Export four-class probabilities and recompute every method's metrics."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for split in SPLITS:
        chosen = [rows[i] for i in case["indices"][split]]
        records = prediction_records(predictions[split])
        if len(records) != len(chosen):
            raise ValueError("Prediction rows do not match the benchmark case")
        labels = ppb_classes([row["target"] for row in chosen])
        metrics[split] = classification_metrics(labels, predictions[split])
        fields = ["row_id", "smiles", "target", "label"] + list(records[0])
        with (directory / (split + "_predictions.csv")).open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row, label, record in zip(chosen, labels, records):
                writer.writerow(
                    dict(
                        row_id=row["row_id"],
                        smiles=row["smiles"],
                        target=row["target"],
                        label=int(label),
                        **record,
                    )
                )
    return metrics


def forest_probabilities(model, features):
    """Keep the four-class column order even when a training subset lacks a grade."""
    import numpy as np

    probabilities = np.zeros((len(features), 4), dtype=float)
    probabilities[:, model.classes_.astype(int)] = model.predict_proba(features)
    return probabilities


def run_rf(manifest, case, directory, settings):
    import joblib
    import numpy as np
    import sklearn
    import rdkit
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem, Descriptors
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.pipeline import Pipeline

    rows = manifest["rows"]
    # Descriptor names and package versions are saved because RDKit's list evolves.
    descriptors = sorted(Descriptors._descList, key=lambda pair: pair[0])
    features = []
    print(
        "[rf] computing fingerprints/descriptors for {} molecules".format(len(rows)),
        flush=True,
    )
    for row_number, row in enumerate(rows, 1):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            raise ValueError("Invalid SMILES at row {}".format(row["row_id"]))
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048, useChirality=True)
        bits = np.zeros(2048, dtype=np.float64)
        DataStructs.ConvertToNumpyArray(fp, bits)
        values = []
        for _, function in descriptors:
            try:
                value = float(function(mol))
            except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
                value = float("nan")
            values.append(value if np.isfinite(value) else np.nan)
        features.append(np.concatenate([bits, values]))
        if row_number % 500 == 0 or row_number == len(rows):
            print("[rf/features] {}/{}".format(row_number, len(rows)), flush=True)
    x, invalid = rf_safe_features(features)
    audit = {split: int(invalid[case["indices"][split]].sum()) for split in SPLITS}
    print(
        "[rf] invalid descriptor entries treated as missing: {}".format(audit),
        flush=True,
    )
    y = ppb_classes([r["target"] for r in rows])
    train, val = case["indices"]["training"], case["indices"]["valid"]
    # Entirely missing descriptor columns are removed using TRAIN only.
    keep = np.isfinite(x[train]).any(axis=0)
    x = x[:, keep]
    preprocessing = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold()),
        ]
    )
    x_train = rf_ready_matrix(preprocessing.fit_transform(x[train]))
    x_val = rf_ready_matrix(preprocessing.transform(x[val]))
    best, best_score, trials = None, -float("inf"), []
    for leaf in (1, 3):
        for max_features in (0.33, 1.0):
            params = dict(
                n_estimators=settings["rf_trees"],
                min_samples_leaf=leaf,
                max_features=max_features,
                random_state=case["model_seed"],
                n_jobs=settings["workers"],
            )
            print(
                "[rf/fit] candidate {}/4 | leaf={} max_features={} trees={}".format(
                    len(trials) + 1, leaf, max_features, settings["rf_trees"]
                ),
                flush=True,
            )
            model = RandomForestClassifier(**params).fit(x_train, y[train])
            score = classification_metrics(y[val], forest_probabilities(model, x_val))["macro_f1"]
            print("[rf/validation] Macro-F1={:.6f}".format(score), flush=True)
            trials.append(dict(parameters=params, validation_macro_f1=score))
            if score > best_score:
                best, best_score = model, score
    joblib.dump(
        dict(
            model=best,
            preprocessing=preprocessing,
            keep=keep,
            target_contract=label_contract(),
            head_type="random_forest_classifier",
            invalid_feature_policy="nonfinite_or_abs_gt_float32_max_to_nan",
            descriptor_names=[name for name, _ in descriptors],
        ),
        Path(directory) / "model.joblib",
    )
    # No refit on validation and no clipping or calibration on held-out data.
    predictions = {
        split: forest_probabilities(
            best, rf_ready_matrix(preprocessing.transform(x[case["indices"][split]]))
        )
        for split in SPLITS
    }
    return dict(
        metrics=save_predictions(directory, rows, case, predictions),
        selection="validation_macro_f1",
        invalid_feature_entries=audit,
        validation_trials=trials,
        selected_parameters=best.get_params(),
        versions=dict(sklearn=sklearn.__version__, rdkit=rdkit.__version__),
        feature_definition="Morgan radius=2 bits=2048 chirality=True + RDKit descriptors",
    )
