"""Shared, immutable sample manifests. No ML dependency is needed to read them."""

import csv
import hashlib
import json
import math
from pathlib import Path
from ppb_task import classify_ppb, label_contract


SPLITS = ("training", "valid", "test")


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_rows(rows):
    if not rows:
        raise ValueError("Empty dataset")
    seen = {}
    for i, row in enumerate(rows):
        if row["row_id"] != i or row["group"] not in SPLITS:
            raise ValueError("Invalid row identity/split at row {}".format(i))
        if not row["smiles"] or not math.isfinite(row["target"]):
            raise ValueError("Missing SMILES or finite target at row {}".format(i))
        if not 0 <= row["target"] <= 1:
            raise ValueError("PPB targets must be on the original [0,1] scale")
        if row.get("target_class") != classify_ppb(row["target"]):
            raise ValueError("PPB class label does not match the boundary contract")
        if row["smiles"] in seen:
            raise ValueError(
                "Duplicate SMILES at rows {} and {}; audit before benchmarking".format(
                    seen[row["smiles"]], i
                )
            )
        seen[row["smiles"]] = i
    for split in SPLITS:
        if sum(row["group"] == split for row in rows) < 2:
            raise ValueError("Need at least two samples in {}".format(split))


def indices_for(rows, fraction, subset_seed):
    """Hash ranking gives platform-independent nested sets; restore source order."""
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("train_fraction must be in (0,1]")
    train = [i for i, row in enumerate(rows) if row["group"] == "training"]
    ranked = sorted(train, key=lambda i: digest([int(subset_seed), i]))
    count = int(math.floor(len(train) * fraction))
    if count < 2:
        raise ValueError("Training subset must contain at least two samples")
    return {
        "training": sorted(ranked[:count]),
        "valid": [i for i, row in enumerate(rows) if row["group"] == "valid"],
        "test": [i for i, row in enumerate(rows) if row["group"] == "test"],
    }


def make_manifest(rows, task_name, split_type, sources, fractions, seeds, subset_seeds):
    rows = [dict(row, target_class=classify_ppb(row["target"])) for row in rows]
    validate_rows(rows)
    if not seeds or len(seeds) != len(subset_seeds):
        raise ValueError("Model and subset seeds must be nonempty, paired lists")
    if len(set(seeds)) != len(seeds) or len(set(subset_seeds)) != len(subset_seeds):
        raise ValueError("Repeated seeds are not independent replicates")
    if any(type(s) is not int or not 0 <= s < 2**32 for s in seeds + subset_seeds):
        raise ValueError("Seeds must be unsigned 32-bit integers")
    fractions = sorted(set(fractions))
    if not fractions:
        raise ValueError("No training fractions requested")
    cases = []
    for seed, subset_seed in zip(seeds, subset_seeds):
        for fraction in fractions:
            indices = indices_for(rows, fraction, subset_seed)
            case = dict(
                model_seed=seed,
                subset_seed=subset_seed,
                train_fraction=fraction,
                indices=indices,
            )
            case["case_id"] = "f{}-seed{}-{}".format(
                format(fraction, ".6g"), seed, digest(case)[:12]
            )
            cases.append(case)
    payload = dict(
        format_version=2,
        task_name=task_name,
        split_type=split_type,
        target_contract=label_contract(),
        sources=sources,
        rows=rows,
        cases=cases,
        subset_algorithm="sha256_rank_v1",
    )
    payload["manifest_id"] = digest(payload)
    return payload


def load_manifest(path, case_id=None):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    identity = payload.pop("manifest_id")
    if (
        payload.get("format_version") != 2
        or payload.get("target_contract") != label_contract()
        or digest(payload) != identity
    ):
        raise ValueError("Invalid or modified benchmark manifest")
    payload["manifest_id"] = identity
    validate_rows(payload["rows"])
    seen = set()
    for case in payload["cases"]:
        if case["case_id"] in seen:
            raise ValueError("Duplicate case identity")
        seen.add(case["case_id"])
        expected = indices_for(payload["rows"], case["train_fraction"], case["subset_seed"])
        if expected != case["indices"]:
            raise ValueError("Case indices are inconsistent with the subset protocol")
    if case_id is None:
        return payload
    cases = [c for c in payload["cases"] if c["case_id"] == case_id]
    if len(cases) != 1:
        raise ValueError("Unknown benchmark case: {}".format(case_id))
    return payload, cases[0]


def select_graph_sets(payload, case, datasets):
    """Validate every SMILES and label, not just subset sizes or row counts."""
    selected = []
    for split, dataset in zip(SPLITS, datasets):
        expected = [r for r in payload["rows"] if r["group"] == split]
        if len(dataset) != len(expected):
            raise ValueError("Graph/manifest split size mismatch: {}".format(split))
        by_id = {}
        for row, molecule in zip(expected, dataset):
            label = float(molecule[2].item())
            if molecule[0] != row["smiles"] or abs(label - row["target"]) > 1e-7:
                raise ValueError(
                    "Graph/manifest SMILES or target mismatch at row {}".format(row["row_id"])
                )
            by_id[row["row_id"]] = molecule
        selected.append([by_id[i] for i in case["indices"][split]])
    return tuple(selected)


def prepare_from_graphs(group_path, bin_path, **kwargs):
    """Export labels from the same DGL file as QeRGCN, never fuzzy-join SMILES."""
    from dgl.data.utils import load_graphs
    from rdkit import Chem

    with open(group_path, encoding="utf-8-sig", newline="") as handle:
        groups = list(csv.DictReader(handle))
    graphs, info = load_graphs(str(bin_path))
    labels = info["labels"].detach().cpu().reshape(-1).tolist()
    if len(graphs) != len(groups) or len(labels) != len(groups):
        raise ValueError("Graph/group/label count mismatch or multi-target data")
    rows, canonical_seen = [], {}
    for i, (row, label) in enumerate(zip(groups, labels)):
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            raise ValueError("Invalid molecule at row {}".format(i))
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if canonical in canonical_seen:
            raise ValueError(
                "Canonical duplicate at rows {} and {}; audit dataset first".format(
                    canonical_seen[canonical], i
                )
            )
        canonical_seen[canonical] = i
        rows.append(dict(row_id=i, smiles=row["smiles"], group=row["group"], target=float(label)))
    sources = dict(group_sha256=file_digest(group_path), bin_sha256=file_digest(bin_path))
    return make_manifest(rows=rows, sources=sources, **kwargs)
