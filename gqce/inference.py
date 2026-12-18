"""Single probability/expected-grade prediction contract for every graph model."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from graph_utils import stable_mask_key
from ppb_task import classification_report, ppb_classes, prediction_records


def graph_forward(model, graph, device, return_logits=False):
    from local_quantum_encoder import transfer_patch_layouts

    if model.local_qmp is not None:
        model.local_qmp.prepare_graph(graph)
    original = graph
    graph = graph.to(device)
    transfer_patch_layouts(original, graph)
    return model(
        graph,
        graph.ndata["node"].float(),
        graph.edata["edge"].long(),
        graph.ndata["smask"].unsqueeze(-1).float(),
        return_raw_prediction=return_logits,
    )[0]


def evaluate_loader(args, model, data_loader, out_path=None):
    model.eval()
    probabilities, targets, records = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for smiles, graph, ppb, masks, fragments in data_loader:
            logits = graph_forward(model, graph, args["device"], return_logits=True)
            raw = ppb.to(args["device"])
            loss = model.classical_head.loss(logits, raw)
            probability = model.classical_head.probabilities_from_logits(logits).cpu().numpy()
            probabilities.append(probability)
            targets.extend(ppb.tolist())
            total_loss += loss.item() * len(smiles)
            if out_path is not None:
                for i, row in enumerate(prediction_records(probability)):
                    records.append(
                        dict(
                            smiles=smiles[i],
                            ppb=float(ppb[i]),
                            label=int(ppb_classes(np.array([ppb[i].item()]))[0]),
                            fragment_smiles=fragments[i],
                            mask_key=stable_mask_key(masks[i]),
                            **row,
                        )
                    )
    if not targets:
        raise ValueError("Cannot evaluate an empty dataset")
    matrix = np.concatenate(probabilities)
    report = classification_report(ppb_classes(targets), matrix)
    report["loss"] = total_loss / len(targets)
    if out_path is not None:
        path = Path(str(out_path) + "_prediction.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(path, index=False)
    return report


def predict_mask(model, graph, node_features, edge_features, mask):
    with torch.no_grad():
        probabilities = model(graph, node_features, edge_features, mask)[0].detach().cpu().numpy()
    return prediction_records(probabilities)[0]
