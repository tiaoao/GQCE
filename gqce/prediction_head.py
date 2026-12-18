"""PPB softmax classification and explicitly selected comparison heads."""

import torch
from torch import nn
from torch.nn import functional as F

from ppb_task import BOUNDARY_ATOL, HEAD_TYPES


def tensor_ppb_classes(values):
    values = values.to(torch.float64).reshape(-1)
    if not torch.isfinite(values).all() or torch.any((values < 0) | (values > 1)):
        raise ValueError("PPB labels must be finite values in [0,1]")
    for boundary in (0.5, 0.9, 0.99):
        point = values.new_tensor(boundary)
        values = torch.where(
            torch.isclose(values, point, atol=BOUNDARY_ATOL, rtol=0), point, values
        )
    return torch.where(
        values < 0.5, 0, torch.where(values < 0.9, 1, torch.where(values <= 0.99, 2, 3))
    ).long()


class PPBPredictionHead(nn.Module):
    """All modes expose four class probabilities; training consumes raw logits.

    Softmax learns four unrestricted class scores with categorical cross-entropy.
    The ordinal control uses one score and three strictly ordered cuts, fixing
    the first cut to zero to remove a redundant shared location shift.
    The regression control learns PPB, then uses the same grade boundaries.
    """

    def __init__(self, in_feats, projection_dropout=0.0, hidden_feats=64, head_type="softmax"):
        super().__init__()
        if head_type not in HEAD_TYPES:
            raise ValueError(f"Unknown head type: {head_type}")
        if min(in_feats, hidden_feats) < 1:
            raise ValueError("Feature widths must be positive")
        self.head_type = head_type
        self.features = nn.Sequential(
            nn.Dropout(projection_dropout),
            nn.LayerNorm(in_feats),
            nn.Linear(in_feats, hidden_feats),
            nn.Tanh(),
        )
        self.output = nn.Linear(hidden_feats, 4 if head_type == "softmax" else 1)
        if head_type == "ordinal":
            self.cutpoint_gaps = nn.Parameter(torch.full((2,), 0.541324854612918))

    def cutpoints(self):
        if self.head_type != "ordinal":
            raise ValueError("Only the ordinal head has cutpoints")
        gaps = F.softplus(self.cutpoint_gaps) + 1e-4
        return torch.cat((gaps.new_zeros(1), gaps.cumsum(0)))

    def forward(self, graph_features, return_logits=False):
        scores = self.output(self.features(graph_features))
        logits = scores - self.cutpoints() if self.head_type == "ordinal" else scores
        return logits if return_logits else self.probabilities_from_logits(logits)

    def probabilities_from_logits(self, logits):
        if self.head_type == "softmax":
            return logits.softmax(-1)
        if self.head_type == "regression_bins":
            return F.one_hot(tensor_ppb_classes(logits.sigmoid()), 4).to(logits.dtype)
        cumulative = logits.sigmoid()
        return torch.cat(
            (
                1 - cumulative[:, :1],
                cumulative[:, :-1] - cumulative[:, 1:],
                cumulative[:, -1:],
            ),
            -1,
        )

    def loss(self, logits, ppb, class_weights=None):
        labels = tensor_ppb_classes(ppb)
        if self.head_type == "ordinal":
            targets = (labels[:, None] > torch.arange(3, device=labels.device)).to(logits.dtype)
            losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(-1)
        elif self.head_type == "softmax":
            losses = F.cross_entropy(logits, labels, reduction="none")
        else:
            # Explicit regression-then-binning baseline, not a legacy task path.
            target = torch.logit(ppb.reshape(-1).to(logits.dtype).clamp(1e-3, 1 - 1e-3))
            losses = F.smooth_l1_loss(logits.reshape(-1), target, reduction="none")
        if class_weights is None:
            return losses.mean()
        weights = class_weights.to(logits.device)[labels]
        return (losses * weights).sum() / weights.sum()
