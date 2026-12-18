"""Shared batching, RNG and pooling-mask identifiers."""

import random

import dgl
import numpy as np
import torch


def set_random_seed(seed=10):
    random.seed(seed)
    np.random.seed(seed)
    dgl.seed(seed)
    dgl.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_molgraphs(data):
    smiles, graphs, labels, masks, fragments = map(list, zip(*data))
    from local_quantum_encoder import batch_patch_layouts

    batched = dgl.batch(graphs)
    batch_patch_layouts(graphs, batched)
    return (
        smiles,
        batched,
        torch.as_tensor(labels, dtype=torch.float64),
        masks,
        fragments,
    )


def stable_mask_key(mask):
    if torch.is_tensor(mask):
        mask = mask.detach().cpu().numpy()
    values = np.asarray(mask).reshape(-1).tolist()
    normalized = [
        int(value) if isinstance(value, (int, float)) and float(value).is_integer() else str(value)
        for value in values
    ]
    if all(isinstance(value, int) for value in normalized):
        normalized.sort()
    return ",".join(map(str, normalized))
