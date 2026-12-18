"""Exercise the PPB CLI on synthetic labels, in an isolated temporary project."""

import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    source = Path(__file__).resolve().parents[1] / "gqce"
    with tempfile.TemporaryDirectory(prefix="gqce-") as directory:
        root = Path(directory)
        code = root / "gqce"
        code.mkdir()
        for module in source.glob("*.py"):
            shutil.copyfile(module, code / module.name)
        data = root / "data" / "origin_data"
        data.mkdir(parents=True)
        task = "PPB_combined_cleaned"
        with (data / f"{task}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["smiles", "group", "ppb"])
            for n, split in enumerate(("training", "training", "valid", "test"), start=2):
                for suffix, label in zip(("O", "N", "F", "Cl"), (0.2, 0.6, 0.95, 1.0)):
                    writer.writerow(["C" * n + suffix, split, label])

        def run(*args):
            process = subprocess.run(
                [sys.executable, *args], cwd=root, capture_output=True, text=True,
                encoding="utf-8", errors="replace",
                env=dict(os.environ, PYTHONUTF8="1", DGLBACKEND="pytorch"),
            )
            if process.returncode:
                sys.stderr.write(process.stdout + process.stderr)
                process.check_returncode()

        run("gqce/build_graph_dataset.py", "--task_name", task,
            "--label_col", "ppb", "--molecules_only")
        run("gqce/ppb_experiments.py", "prepare", "--seeds", "2022")
        run("gqce/ppb_experiments.py", "run", "--suite", "main", "--methods", "gqce",
            "--seeds", "2022", "--epochs", "1", "--device", "cpu", "--no-tune", "--execute")
        if not (root / "result/ppb_experiments/latest_plan.json").is_file():
            raise RuntimeError("The training command did not save its plan")
    print("PPB smoke test passed on synthetic labels (one CPU epoch).")


if __name__ == "__main__":
    main()
