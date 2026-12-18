"""BBBP binary labels, predictions and loss, independent of PPB grade bins."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def label_contract():
    return {
        "task": "BBBP",
        "target_column": "p_np",
        "classes": [0, 1],
        "positive_class": 1,
        "prediction": "two_class_softmax",
        "loss": "categorical_cross_entropy",
        "selection_metric": "roc_auc",
        "pr_auc_definition": "average_precision",
    }


def binary_labels(values):
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    array = np.asarray(values, dtype=float).reshape(-1)
    if not len(array) or not np.isfinite(array).all() or not np.isin(array, [0, 1]).all():
        raise ValueError("BBBP labels must be nonempty, finite original 0/1 labels")
    return array.astype(np.int64)


def binary_classification_weights(counts, mode="sqrt_balanced", device="cpu"):
    """Use only training counts; PPB's four-class helper must not be reused."""
    if mode not in ("none", "balanced", "sqrt_balanced"):
        raise ValueError(f"Unknown class weighting: {mode}")
    if mode == "none":
        return None
    counts = np.asarray(counts, dtype=float)
    if counts.shape != (2,) or not np.isfinite(counts).all() or np.any(counts <= 0):
        raise ValueError("BBBP weighting requires two positive training counts")
    weights = counts.sum() / (2 * counts)
    if mode == "sqrt_balanced":
        weights = np.sqrt(weights)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def binary_metrics(labels, probabilities):
    """AUROC consumes positive-class probability, never the hard prediction."""
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        balanced_accuracy_score,
        f1_score,
        matthews_corrcoef,
        roc_auc_score,
    )

    targets = binary_labels(labels)
    if torch.is_tensor(probabilities):
        probabilities = probabilities.detach().cpu().numpy()
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(targets), 2):
        raise ValueError("BBBP probabilities must have shape (number of labels, 2)")
    if (not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Expected finite normalized two-class probabilities")
    if len(np.unique(targets)) != 2:
        raise ValueError("AUROC requires both BBBP classes in the evaluated split")
    predictions = probabilities.argmax(axis=1)
    return {
        "roc_auc": float(roc_auc_score(targets, probabilities[:, 1])),
        "pr_auc": float(average_precision_score(targets, probabilities[:, 1])),
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(targets, predictions)),
    }


class BinaryPredictionHead(nn.Module):
    """Retain the GQCE head structure and train two unrestricted class logits."""

    def __init__(self, in_feats, projection_dropout=0.1, hidden_feats=128):
        super().__init__()
        if min(in_feats, hidden_feats) < 1:
            raise ValueError("Feature widths must be positive")
        self.head_type = "softmax_binary"
        self.features = nn.Sequential(
            nn.Dropout(projection_dropout),
            nn.LayerNorm(in_feats),
            nn.Linear(in_feats, hidden_feats),
            nn.Tanh(),
        )
        self.output = nn.Linear(hidden_feats, 2)

    def forward(self, graph_features, return_logits=False):
        logits = self.output(self.features(graph_features))
        return logits if return_logits else self.probabilities_from_logits(logits)

    @staticmethod
    def probabilities_from_logits(logits):
        return logits.softmax(dim=-1)

    @staticmethod
    def loss(logits, labels, class_weights=None):
        labels = labels.reshape(-1).to(device=logits.device)
        if (not torch.isfinite(labels).all()
                or not torch.all((labels == 0) | (labels == 1))):
            raise ValueError("Binary loss requires original 0/1 labels")
        labels = labels.long()
        losses = F.cross_entropy(logits, labels, reduction="none")
        if class_weights is None:
            return losses.mean()
        class_weights = class_weights.to(device=logits.device, dtype=logits.dtype)
        if (class_weights.shape != (2,) or not torch.isfinite(class_weights).all()
                or torch.any(class_weights <= 0)):
            raise ValueError("Expected two finite positive class weights")
        weights = class_weights[labels]
        return (losses * weights).sum() / weights.sum()
