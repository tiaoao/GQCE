"""One PPB four-grade contract for labels, probabilities, metrics and exports."""

import math

import numpy as np

TARGET_SCHEMA = "ppb_four_grades_v1"
BOUNDARY_ATOL = 1e-7  # Repair float32 serialization at the declared grade boundaries.
CLASS_NAMES = ("low", "moderate", "high", "very_high")
PROBABILITY_COLUMNS = tuple(f"prob_{i}" for i in range(4))
METRIC_NAMES = ("macro_f1", "accuracy", "balanced_accuracy", "ordinal_mae", "mcc")
HEAD_TYPES = ("softmax", "ordinal", "regression_bins")


def label_contract():
    return dict(
        schema=TARGET_SCHEMA,
        boundary_atol=BOUNDARY_ATOL,
        class_names=list(CLASS_NAMES),
        intervals=["[0,0.50)", "[0.50,0.90)", "[0.90,0.99]", "(0.99,1]"],
    )


def classify_ppb(value):
    """Scalar counterpart, usable by immutable benchmark manifests."""
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("PPB must be finite and on the original [0,1] scale")
    for boundary in (0.5, 0.9, 0.99):
        if abs(value - boundary) <= BOUNDARY_ATOL:
            value = boundary
    return 0 if value < 0.5 else 1 if value < 0.9 else 2 if value <= 0.99 else 3


def ppb_classes(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("PPB must be finite and on the original [0,1] scale")
    repaired = values.copy()
    for boundary in (0.5, 0.9, 0.99):
        repaired[np.isclose(repaired, boundary, atol=BOUNDARY_ATOL, rtol=0)] = boundary
    return np.select(
        [repaired < 0.5, repaired < 0.9, repaired <= 0.99], [0, 1, 2], default=3
    ).astype(np.int64)


def validate_probabilities(probabilities):
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 4 or not len(values):
        raise ValueError("Expected a nonempty [samples,4] probability matrix")
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Invalid class probabilities")
    if not np.allclose(values.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError("Class probabilities must sum to one; logits are not accepted")
    return values


def classification_report(targets, probabilities):
    probabilities = validate_probabilities(probabilities)
    original = np.asarray(targets)
    if original.shape != (len(probabilities),) or not np.isfinite(original).all():
        raise ValueError("Class labels must match all prediction rows")
    labels = original.astype(np.int64)
    if not np.array_equal(original, labels) or np.any((labels < 0) | (labels > 3)):
        raise ValueError("Expected integer class labels in [0,3], not continuous PPB")
    prediction = probabilities.argmax(1)
    confusion = np.zeros((4, 4), dtype=np.int64)
    np.add.at(confusion, (labels, prediction), 1)
    true_count, pred_count = confusion.sum(1), confusion.sum(0)
    tp = confusion.diagonal()
    precision = np.divide(tp, pred_count, out=np.zeros(4), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros(4), where=true_count > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(4),
        where=(precision + recall) > 0,
    )
    n = len(labels)
    denominator = math.sqrt(
        max(
            0.0,
            float(n * n - pred_count @ pred_count) * float(n * n - true_count @ true_count),
        )
    )
    metrics = dict(
        macro_f1=float(f1.mean()),
        accuracy=float(tp.sum() / n),
        balanced_accuracy=float(recall[true_count > 0].mean()),
        ordinal_mae=float(np.abs(prediction - labels).mean()),
        mcc=float((tp.sum() * n - pred_count @ true_count) / denominator) if denominator else 0.0,
    )
    per_class = [
        dict(
            class_id=i,
            name=CLASS_NAMES[i],
            support=int(true_count[i]),
            precision=float(precision[i]),
            recall=float(recall[i]),
            f1=float(f1[i]),
        )
        for i in range(4)
    ]
    return dict(metrics=metrics, confusion_matrix=confusion.tolist(), per_class=per_class)


def classification_metrics(targets, probabilities):
    return classification_report(targets, probabilities)["metrics"]


def prediction_records(probabilities):
    values = validate_probabilities(probabilities)
    result = []
    for row in values:
        grade = int(row.argmax())
        result.append(
            dict(
                pred=float(row @ np.arange(4)),
                pred_class=grade,
                pred_name=CLASS_NAMES[grade],
                prob_high=float(row[2:].sum()),
                **{key: float(value) for key, value in zip(PROBABILITY_COLUMNS, row)},
                prediction_quantity="expected_grade",
                target_schema=TARGET_SCHEMA,
            )
        )
    return result
