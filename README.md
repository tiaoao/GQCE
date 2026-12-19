# GQCE · Graph-Conditioned Quantum Circuit Encoder

GQCE simulates a quantum circuit on each atom’s local neighborhood, then updates the atom state through a gated residual connection. The [model](gqce/gqce_model.py) uses three excitations, two [circuit blocks](gqce/local_quantum_encoder.py) per message and two rounds of message passing by default.

## Training environment

The experiments used an **NVIDIA GeForce RTX 4090**. For GPU training on Linux, use CUDA-enabled builds of PyTorch and DGL compatible with each other and your NVIDIA driver.

Use [requirements.txt](requirements.txt) as a reference for the remaining dependencies. The Linux package list is untested, and the exact software versions used for training have not been verified.

## Quick check

From the repository root, check that PyTorch detects the GPU, then run a small CPU test.

```bash
python -c "import torch; print(torch.cuda.get_device_name(0))"
python tools/smoke_ppb.py
```

The quick check runs one CPU epoch on 16 molecules with synthetic labels. No study data or pretrained weights are needed.

## PPB · Plasma protein binding

The original PPB data and split assignments are not included. To train the four-class model, place a UTF-8 CSV at `data/origin_data/PPB_combined_cleaned.csv` with three columns.

| Column | Value |
| --- | --- |
| `smiles` | A unique molecular structure in SMILES format |
| `PPB_combined` | Binding fraction from 0 to 1 |
| `group` | `training`, `valid` or `test` |

```bash
python gqce/build_graph_dataset.py --task_name PPB_combined_cleaned --label_col PPB_combined --molecules_only
python gqce/ppb_experiments.py prepare
python gqce/ppb_experiments.py run --suite main --methods gqce --device cuda --execute
```

Omit `--methods gqce` to include the six classical baselines. Omit `--execute` to preview the runs.

## BBBP · Blood–brain barrier penetration

The preparation step downloads the [FP-GNN archive](https://github.com/idrugLab/FP-GNN) and requires a RAR-capable extractor such as `bsdtar`. To use a local CSV with `smiles` and binary `p_np` labels, append `--csv path/to/bbbp.csv` to the first command.

```bash
python gqce/bbbp_experiments.py prepare
python gqce/bbbp_experiments.py train --device cuda
```

Both tasks use training seeds **2022, 2032 and 2042** on a fixed split. Outputs are saved under `result/`.
