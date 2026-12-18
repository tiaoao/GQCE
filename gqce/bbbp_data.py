"""Auditable BBBP preparation: one fixed split, shared by every training seed.

The default CSV is the 2,039-row release in FP-GNN's official Data.rar.
Published rows and labels are preserved; duplicate/conflict statistics are
audited without changing the benchmark samples. Deduplication is opt-in.
"""

import csv
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path

from bbbp_task import binary_labels, label_contract


SCHEMA_VERSION = "bbbp_fixed_random_v1"
SPLITS = ("training", "valid", "test")
SOURCE_URL = "https://raw.githubusercontent.com/idrugLab/FP-GNN/main/Data.rar"
SOURCE_MEMBER = "Data/MoleculeNet/bbbp.csv"
SOURCE_SHA256 = "a61e17872cbec0743a6147dc802a1f7550acfe8dc1053f881f4c42a3ce2dc597"
ARCHIVE_SHA256 = "a85e5af74246a49cd71b483ae67167fe099a3402e6512c5cb213e78fd8ea3fdb"


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def _manifest_digest(manifest):
    return digest({k: v for k, v in manifest.items()
                   if k not in ("manifest_id", "project_root_relative")})


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)
                         + "\n", encoding="utf-8")
    temporary.replace(path)


def _relative(path, root):
    return Path(path).resolve().relative_to(root).as_posix()


def _project_file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("BBBP manifest artifacts must stay within the project")
    return path


def _source_file(root, source_csv):
    raw_dir = root / "data" / "bbbp" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if source_csv is not None:
        source = Path(source_csv).resolve()
        source_hash = file_digest(source)
        destination = raw_dir / f"custom-{source_hash[:16]}.csv"
        if not destination.exists():
            shutil.copyfile(source, destination)
        if file_digest(destination) != source_hash:
            raise ValueError("Existing custom BBBP source copy has changed")
        return destination, {"kind": "user_csv", "original_name": source.name}
    source = raw_dir / "FP-GNN_bbbp.csv"
    if not source.exists():
        archive = raw_dir / "FP-GNN_Data.rar"
        if not archive.exists():
            temporary = archive.with_suffix(".rar.part")
            with urllib.request.urlopen(SOURCE_URL, timeout=60) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
            if file_digest(temporary) != ARCHIVE_SHA256:
                raise ValueError("FP-GNN source archive changed; inspect before using a new release")
            temporary.replace(archive)
        if file_digest(archive) != ARCHIVE_SHA256:
            raise ValueError("FP-GNN source archive checksum mismatch")
        command = shutil.which("bsdtar") or shutil.which("tar")
        if command is None:
            raise RuntimeError("Extract Data/MoleculeNet/bbbp.csv from FP-GNN Data.rar, "
                               "or provide --csv; tar/bsdtar was not found")
        result = subprocess.run([command, "-xOf", str(archive), SOURCE_MEMBER],
                                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if hashlib.sha256(result.stdout).hexdigest() != SOURCE_SHA256:
            raise ValueError("Extracted FP-GNN BBBP CSV checksum mismatch")
        source.write_bytes(result.stdout)
    if file_digest(source) != SOURCE_SHA256:
        raise ValueError("Bundled FP-GNN BBBP CSV changed; use --csv for a different release")
    return source, {"kind": "FP-GNN_official_release", "url": SOURCE_URL,
                    "archive_member": SOURCE_MEMBER, "archive_sha256": ARCHIVE_SHA256}


def _read_source(source, cleaning):
    from rdkit import Chem, rdBase

    if cleaning not in ("published", "deduplicated"):
        raise ValueError("cleaning must be 'published' or 'deduplicated'")
    reader = csv.DictReader(io.StringIO(source.read_text(encoding="utf-8-sig")))
    columns = {name.lower(): name for name in (reader.fieldnames or [])}
    if "smiles" not in columns or "p_np" not in columns:
        raise ValueError("BBBP CSV must contain smiles and p_np columns")
    valid, excluded = [], []
    source_count = 0
    for source_id, row in enumerate(reader):
        source_count += 1
        smiles = (row[columns["smiles"]] or "").strip()
        try:
            label = int(binary_labels([row[columns["p_np"]]])[0])
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid BBBP label at source row {source_id}: {error}") from error
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            excluded.append({"source_row_id": source_id, "smiles": smiles,
                             "label": label, "reason": "invalid_or_empty_smiles"})
            continue
        valid.append({"source_row_id": source_id, "smiles": smiles, "label": label,
                      "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=True)})
    grouped = defaultdict(list)
    for row in valid:
        grouped[row["canonical_smiles"]].append(row)
    duplicate_groups = []
    for canonical, rows in grouped.items():
        if len(rows) > 1:
            duplicate_groups.append({
                "canonical_smiles": canonical,
                "source_row_ids": [row["source_row_id"] for row in rows],
                "labels": [row["label"] for row in rows],
                "conflicting_labels": len({row["label"] for row in rows}) > 1,
            })
    if cleaning == "deduplicated":
        retained = []
        for rows in grouped.values():
            if len({row["label"] for row in rows}) > 1:
                for row in rows:
                    excluded.append(dict(row, reason="conflicting_canonical_labels"))
            else:
                retained.append(rows[0])
                for row in rows[1:]:
                    excluded.append(dict(row, reason="duplicate_canonical_same_label"))
        valid = sorted(retained, key=lambda row: row["source_row_id"])
    audit = {"source_rows": source_count, "valid_source_rows": len(valid)
             if cleaning == "published" else source_count - sum(
                 row["reason"] == "invalid_or_empty_smiles" for row in excluded),
             "retained_rows": len(valid), "canonical_molecules": len(grouped),
             "duplicate_extra_rows": sum(len(rows) - 1 for rows in grouped.values()),
             "conflicting_canonical_groups": sum(row["conflicting_labels"] for row in duplicate_groups),
             "duplicate_groups": duplicate_groups, "excluded_rows": excluded,
             "rdkit_version": rdBase.rdkitVersion, "cleaning": cleaning,
             "fragment_policy": "retain_full_disconnected_molecule",
             "canonical_policy": "RDKit canonical isomeric SMILES; no salt or tautomer standardization"}
    return valid, audit


def _fixed_split(rows, split_seed):
    order = list(range(len(rows)))
    random.Random(split_seed).shuffle(order)
    training_end, valid_size = int(0.8 * len(rows)), int(0.1 * len(rows))
    indices = {"training": order[:training_end],
               "valid": order[training_end:training_end + valid_size],
               "test": order[training_end + valid_size:]}
    for split, selected in indices.items():
        if {rows[index]["label"] for index in selected} != {0, 1}:
            raise ValueError(f"Fixed split {split!r} lacks a BBBP class; "
                             "select and document a different split seed explicitly")
        for index in selected:
            rows[index]["group"] = split
    for index, row in enumerate(rows):
        row["row_id"] = index
    return indices


def _cross_split_overlap(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["canonical_smiles"]].append(row)
    return [{"canonical_smiles": canonical,
             "rows": [{key: row[key] for key in ("row_id", "source_row_id", "group", "label")}
                      for row in members]}
            for canonical, members in groups.items() if len({row["group"] for row in members}) > 1]


def prepare_dataset(project_root, source_csv=None, split_seed=2022, cleaning="published"):
    """Prepare full data once; training seeds never enter this split identity."""
    import dgl
    import torch
    from dgl.data.utils import save_graphs
    from rdkit import rdBase
    import build_data

    root = Path(project_root).resolve()
    source, provenance = _source_file(root, source_csv)
    recipe = {"schema_version": SCHEMA_VERSION, "source_sha256": file_digest(source),
              "split_seed": int(split_seed), "cleaning": cleaning,
              "rdkit_version": rdBase.rdkitVersion, "dgl_version": dgl.__version__,
              "preparation_sha256": file_digest(__file__),
              "graph_builder_sha256": file_digest(build_data.__file__)}
    directory = root / "data" / "bbbp" / f"prepared-{digest(recipe)[:16]}"
    prepared_manifest = directory / "manifest.json"
    alias = root / "data" / "bbbp" / "manifest.json"
    if prepared_manifest.exists():
        manifest, _ = load_datasets(prepared_manifest, splits=())
        _write_json(alias, dict(manifest, project_root_relative="../.."))
        return alias
    rows, audit = _read_source(source, cleaning)
    indices = _fixed_split(rows, int(split_seed))
    overlap = _cross_split_overlap(rows)
    audit["cross_split_canonical_overlap"] = overlap
    audit["cross_split_canonical_overlap_count"] = len(overlap)
    directory.mkdir(parents=True, exist_ok=True)
    graph_path, rows_path, audit_path = (directory / name for name in ("graphs.bin", "rows.csv", "audit.json"))
    graphs = [build_data.build_molecular_graph(row["smiles"], []) for row in rows]
    save_graphs(str(graph_path), graphs,
                {"labels": torch.tensor([row["label"] for row in rows], dtype=torch.int64)})
    with rows_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_id", "source_row_id", "smiles",
                                                    "canonical_smiles", "label", "group"])
        writer.writeheader()
        writer.writerows(rows)
    _write_json(audit_path, audit)
    counts = {split: [sum(rows[index]["label"] == label for index in selected)
                     for label in (0, 1)] for split, selected in indices.items()}
    manifest = {
        "schema_version": SCHEMA_VERSION, "dataset": "BBBP",
        "project_root_relative": "../../..", "split_seed": int(split_seed),
        "split_type": "fixed_random", "split_ratios": [0.8, 0.1, 0.1],
        "split_algorithm": "python_random_shuffle_int80_int10_remainder",
        "training_seeds_change_split": False, "recipe": recipe,
        "target_contract": label_contract(), "cleaning": cleaning,
        "source": dict(provenance, relative=_relative(source, root), sha256=file_digest(source)),
        "artifacts": {name: {"relative": _relative(path, root), "sha256": file_digest(path)}
                      for name, path in (("graphs", graph_path), ("rows", rows_path), ("audit", audit_path))},
        "indices": indices, "counts": counts,
        "sample_counts": {split: len(selected) for split, selected in indices.items()},
        "num_rows": len(rows), "cross_split_canonical_overlap_count": len(overlap),
        "comparison_note": (
            "Published source rows and type of random protocol; original literature seeds/test sets are not recovered"
            if cleaning == "published" else
            "Deduplicated data is a separate benchmark; original literature scores do not use this sample set"
        ),
    }
    manifest["manifest_id"] = _manifest_digest(manifest)
    _write_json(prepared_manifest, manifest)
    _write_json(alias, dict(manifest, project_root_relative="../.."))
    if overlap:
        print(f"BBBP source-row policy retains {len(overlap)} canonical molecules across splits; "
              f"see {audit_path}. Use --cleaning deduplicated for a separate cleaned benchmark.")
    return alias


def _load_selected_graphs(path, indices):
    """DGL 2.2 on Windows requires an ASCII path for indexed graph reads."""
    from dgl.data.utils import load_graphs

    if os.name != "nt" or str(path).isascii():
        return load_graphs(str(path), indices)
    try:
        relative = os.path.relpath(path)
    except ValueError:  # Different Windows drives.
        relative = None
    if relative and relative.isascii():
        return load_graphs(relative, indices)

    # Keep indexed reads even if the directory below the working tree is non-ASCII.
    use_cwd = not tempfile.gettempdir().isascii()
    with tempfile.TemporaryDirectory(dir="." if use_cwd else None) as directory:
        local = Path(directory) / "graphs.bin"
        shutil.copyfile(path, local)
        return load_graphs(os.path.relpath(local) if use_cwd else str(local), indices)


def load_datasets(manifest_path, splits=SPLITS):
    """Validate data hashes and alignment; callers can defer reading test graphs."""
    import torch

    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("target_contract") != label_contract():
        raise ValueError("Incompatible BBBP manifest or target contract")
    if manifest.get("manifest_id") != _manifest_digest(manifest):
        raise ValueError("BBBP manifest contents changed")
    root = (manifest_path.parent / manifest["project_root_relative"]).resolve()
    for item in (manifest["source"], *manifest["artifacts"].values()):
        if file_digest(_project_file(root, item["relative"])) != item["sha256"]:
            raise ValueError(f"BBBP artifact changed: {item['relative']}")
    with _project_file(root, manifest["artifacts"]["rows"]["relative"]).open(
            newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    indices = manifest["indices"]
    flat = [index for split in SPLITS for index in indices[split]]
    if len(rows) != manifest["num_rows"] or sorted(flat) != list(range(len(rows))):
        raise ValueError("BBBP split indices must partition every prepared row exactly once")
    for split in SPLITS:
        selected = indices[split]
        counts = [0, 0]
        for index in selected:
            row = rows[index]
            if int(row["row_id"]) != index or row["group"] != split:
                raise ValueError("BBBP row/split alignment changed")
            label = int(binary_labels([row["label"]])[0])
            counts[label] += 1
        if counts != manifest["counts"][split] or len(selected) != manifest["sample_counts"][split]:
            raise ValueError("BBBP split class counts changed")
    if not set(splits).issubset(SPLITS):
        raise ValueError("Unknown BBBP split")
    if not splits:
        return manifest, {}
    requested = [index for split in splits for index in indices[split]]
    graph_path = _project_file(root, manifest["artifacts"]["graphs"]["relative"])
    graphs, info = _load_selected_graphs(graph_path, requested)
    labels = info["labels"].reshape(-1)
    if len(labels) != len(rows) or labels.dtype != torch.int64:
        raise ValueError("BBBP graph labels do not match prepared rows")
    datasets, position = {}, 0
    for split in splits:
        items = []
        for index in indices[split]:
            graph, row = graphs[position], rows[index]
            position += 1
            if (int(labels[index]) != int(row["label"])
                    or set(graph.edata) != {"edge"} or graph.ndata["node"].shape[1] != 40):
                raise ValueError("BBBP graph/label/feature alignment changed")
            items.append([row["smiles"], graph, int(row["label"]), -1, row["smiles"]])
        datasets[split] = items
    return manifest, datasets
