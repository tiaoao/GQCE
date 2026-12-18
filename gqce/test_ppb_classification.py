"""Grade boundaries, ordered probabilities, task heads and end-to-end exports."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import dgl
import numpy as np
import pandas as pd
import torch

from build_data import build_molecular_graph
from experiment_config import load_run_config, resolve_run_context
from graph_utils import set_random_seed
from gqce_model import GQCE, RGCN
from model_schema import GRAPH_DATA_TAG
from ppb_task import (
    PROBABILITY_COLUMNS,
    classify_ppb,
    ppb_classes,
    classification_metrics,
    classification_report,
    prediction_records,
)
from prediction_head import PPBPredictionHead, tensor_ppb_classes
from prediction_summary import summarize_predictions
from fragment_attribution import (
    calculate_fragment_attribution,
    calculate_core_r_attribution,
)
from model_factory import build_model_from_run_args

torch.set_num_threads(1)


def fixture(root):
    smiles = [
        "CCO",
        "CCN",
        "CCF",
        "CCC",
        "CCCO",
        "CCCN",
        "CCCF",
        "CCCC",
        "CCOC",
        "CCNC",
        "CCCCO",
        "CCCCN",
    ]
    labels = [0.1, 0.7, 0.95, 0.995] * 3
    graphs = [build_molecular_graph(value, []) for value in smiles]
    data = root / "data" / "graph_data"
    data.mkdir(parents=True, exist_ok=True)
    task = "fixture_" + GRAPH_DATA_TAG
    dgl.save_graphs(
        str(data / (task + ".bin")),
        graphs,
        {"labels": torch.tensor(labels, dtype=torch.float64)},
    )
    pd.DataFrame(
        {"smiles": smiles, "group": ["training"] * 4 + ["valid"] * 4 + ["test"] * 4}
    ).to_csv(data / (task + "_group.csv"), index=False)
    return graphs, smiles, labels


class GradeContractTests(unittest.TestCase):
    def test_float32_and_float64_boundaries_share_one_contract(self):
        values = np.array([0, 0.4999, 0.5, 0.8999, 0.9, 0.9899, 0.99, 0.9901, 1])
        expected = [0, 0, 1, 1, 2, 2, 2, 3, 3]
        for dtype in (np.float32, np.float64):
            source = values.astype(dtype)
            self.assertEqual(ppb_classes(source).tolist(), expected)
            self.assertEqual([classify_ppb(value) for value in source], expected)
            self.assertEqual(tensor_ppb_classes(torch.from_numpy(source)).tolist(), expected)
        for invalid in (float("nan"), float("inf"), -0.1, 1.01):
            with self.assertRaises(ValueError):
                classify_ppb(invalid)

    def test_local_dataset_counts_and_boundary_repairs(self):
        path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "origin_data"
            / "PPB_combined_cleaned.csv"
        )
        if not path.is_file():
            self.skipTest("The project dataset is not present on this host")
        frame = pd.read_csv(path)
        if len(frame) != 6173:
            self.skipTest("A different dataset revision is present")
        classes = ppb_classes(frame["PPB_combined"])
        self.assertEqual(np.bincount(classes, minlength=4).tolist(), [1181, 1693, 2597, 702])
        raw = frame["PPB_combined"].to_numpy()
        naive = np.select([raw < 0.5, raw < 0.9, raw <= 0.99], [0, 1, 2], default=3)
        self.assertEqual(int((naive != classes).sum()), 582)

    def test_metrics_match_sklearn_and_distinguish_grade_distance(self):
        from sklearn.metrics import (
            accuracy_score,
            f1_score,
            balanced_accuracy_score,
            matthews_corrcoef,
        )

        labels = np.array([0, 1, 2, 3, 0, 1, 2, 3])
        predicted = np.array([0, 1, 3, 2, 1, 1, 2, 3])
        probabilities = np.eye(4)[predicted]
        result = classification_metrics(labels, probabilities)
        self.assertAlmostEqual(result["accuracy"], accuracy_score(labels, predicted))
        self.assertAlmostEqual(result["macro_f1"], f1_score(labels, predicted, average="macro"))
        self.assertAlmostEqual(
            result["balanced_accuracy"], balanced_accuracy_score(labels, predicted)
        )
        self.assertAlmostEqual(result["mcc"], matthews_corrcoef(labels, predicted))
        self.assertEqual(classification_metrics([0], np.eye(4)[[3]])["ordinal_mae"], 3)
        self.assertEqual(classification_metrics([0], np.eye(4)[[1]])["ordinal_mae"], 1)
        self.assertEqual(len(classification_report(labels, probabilities)["per_class"]), 4)

    def test_expected_grade_and_category_are_exported_separately(self):
        row = prediction_records([[0.1, 0.2, 0.3, 0.4]])[0]
        self.assertAlmostEqual(row["pred"], 2)
        self.assertEqual(row["pred_class"], 3)
        self.assertAlmostEqual(row["prob_high"], 0.7)
        self.assertEqual(row["prediction_quantity"], "expected_grade")
        for values in ([[1, 1, 0, 0]], [[-1, 1, 1, 0]], [[float("nan")] * 4]):
            with self.assertRaises(ValueError):
                prediction_records(values)


class PredictionHeadTests(unittest.TestCase):
    def test_primary_softmax_head_matches_categorical_cross_entropy(self):
        head = PPBPredictionHead(8)
        self.assertEqual(head.head_type, "softmax")
        logits = head(torch.randn(4, 8), return_logits=True)
        labels = torch.arange(4)
        actual = head.loss(logits, torch.tensor([0.1, 0.7, 0.95, 0.995]))
        torch.testing.assert_close(actual, torch.nn.functional.cross_entropy(logits, labels))
        torch.testing.assert_close(head.probabilities_from_logits(logits), logits.softmax(-1))

    def test_all_encoders_use_the_same_classification_head(self):
        models = []
        for variant in ("quantum", "dephased", "identity", "classical"):
            set_random_seed(25)
            models.append(
                RGCN(40, [64, 64, 128])
                if variant == "classical"
                else GQCE(local_operator=variant)
            )
        reference = models[0].classical_head.state_dict()
        for model in models:
            self.assertEqual(model.classical_head.head_type, "softmax")
            for name, value in model.classical_head.state_dict().items():
                torch.testing.assert_close(value, reference[name], atol=0, rtol=0)

    def test_training_interfaces_require_an_explicit_head(self):
        from train_ppb import build_parser
        from benchmark import parser

        for cli, arguments in (
            (build_parser(), ["--task_name", "x"]),
            (parser(), ["run", "--manifest", "x.json"]),
        ):
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cli.parse_args(arguments)

    def test_all_heads_return_four_probabilities_and_finite_gradients(self):
        for mode in ("ordinal", "softmax", "regression_bins"):
            head = PPBPredictionHead(8, hidden_feats=6, head_type=mode)
            features = torch.randn(4, 8)
            logits = head(features, return_logits=True)
            probability = head.probabilities_from_logits(logits)
            self.assertEqual(probability.shape, (4, 4))
            self.assertTrue((probability >= 0).all())
            torch.testing.assert_close(probability.sum(-1), torch.ones(4))
            loss = head.loss(logits, torch.tensor([0.1, 0.7, 0.95, 0.995]), torch.ones(4))
            loss.backward()
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in head.parameters() if p.grad is not None)
            )

    def test_ordinal_thresholds_remain_ordered_after_updates(self):
        head = PPBPredictionHead(8, head_type="ordinal")
        optimizer = torch.optim.Adam(head.parameters(), lr=0.1)
        features = torch.randn(4, 8)
        for _ in range(15):
            optimizer.zero_grad()
            logits = head(features, return_logits=True)
            head.loss(logits, torch.tensor([0.1, 0.7, 0.95, 0.995])).backward()
            optimizer.step()
        self.assertEqual(head.cutpoints()[0].item(), 0)
        self.assertTrue((head.cutpoints().diff() > 0).all())
        cumulative = head(features, return_logits=True).sigmoid()
        self.assertTrue((cumulative[:, :-1] >= cumulative[:, 1:]).all())

    def test_encoder_initialization_is_paired_across_head_types(self):
        models = {}
        for mode in ("ordinal", "softmax", "regression_bins"):
            set_random_seed(31)
            models[mode] = GQCE(atom_hidden_feats=4, node_out_feats=8, head_type=mode)
        reference = models["ordinal"].state_dict()
        for model in models.values():
            for name, value in model.state_dict().items():
                if name.startswith(("atom_encoder.", "graph_encoder.")):
                    torch.testing.assert_close(value, reference[name], atol=0, rtol=0)


class ClassificationPipelineTests(unittest.TestCase):
    def test_every_head_trains_reloads_and_selects_validation_macro_f1(self):
        import ppb_training as training
        import experiment_config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graphs, _, _ = fixture(root)
            with (
                patch.object(training, "PROJECT_ROOT", root),
                patch.object(experiment_config, "PROJECT_ROOT", root),
            ):
                for mode in ("ordinal", "softmax", "regression_bins"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = training.train_classifier(
                            1,
                            "fixture",
                            variant="identity",
                            head_type=mode,
                            num_epochs=2,
                            batch_size=4,
                            device="cpu",
                        )
                    run_dir = Path(result["directories"]["model_dir"])
                    payload = load_run_config(run_dir)
                    args = payload["resolved_args"]
                    self.assertEqual(args["class_counts"]["training"], [1, 1, 1, 1])
                    self.assertEqual(args["selection_metric"], "macro_f1")
                    history = pd.read_csv(
                        Path(result["directories"]["result_dir"]) / "seed_1_history.csv"
                    )
                    self.assertAlmostEqual(
                        history["macro_f1"].max(),
                        result["runs"][0]["metrics"]["valid"]["macro_f1"],
                    )
                    model = build_model_from_run_args(args).eval()
                    training.load_checkpoint(
                        model, run_dir / (args["task_name"] + "_1_early_stop.pth"), args
                    )
                    actual = model(
                        dgl.batch(graphs[8:]),
                        torch.cat([g.ndata["node"] for g in graphs[8:]]),
                        torch.cat([g.edata["edge"] for g in graphs[8:]]),
                        torch.ones(sum(g.num_nodes() for g in graphs[8:]), 1),
                    )[0]
                    saved = pd.read_csv(
                        next(
                            Path(result["directories"]["prediction_dir"]).glob(
                                "*_test_prediction.csv"
                            )
                        )
                    )
                    np.testing.assert_allclose(
                        actual.detach(), saved[list(PROBABILITY_COLUMNS)], atol=1e-7
                    )
                    self.assertTrue((saved["pred"] <= 3).all())

    def test_interrupted_training_resumes_exactly(self):
        import ppb_training as training
        import experiment_config

        with tempfile.TemporaryDirectory() as directory:
            reference_root, resumed_root = (
                Path(directory) / "reference",
                Path(directory) / "resumed",
            )
            fixture(reference_root)
            fixture(resumed_root)
            for name in (
                "fixture_" + GRAPH_DATA_TAG + ".bin",
                "fixture_" + GRAPH_DATA_TAG + "_group.csv",
            ):
                (resumed_root / "data" / "graph_data" / name).write_bytes(
                    (reference_root / "data" / "graph_data" / name).read_bytes()
                )
            with (
                patch.object(training, "PROJECT_ROOT", reference_root),
                patch.object(experiment_config, "PROJECT_ROOT", reference_root),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                reference = training.train_classifier(
                    1,
                    "fixture",
                    variant="identity",
                    num_epochs=2,
                    batch_size=4,
                    device="cpu",
                )
            original = training.atomic_save

            def interrupt_after_save(value, path):
                original(value, path)
                if str(path).endswith("_latest.pth") and value["epoch"] == 1:
                    raise InterruptedError(
                        "simulated interruption after saving complete epoch state"
                    )

            with (
                patch.object(training, "PROJECT_ROOT", resumed_root),
                patch.object(experiment_config, "PROJECT_ROOT", resumed_root),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                with patch.object(training, "atomic_save", side_effect=interrupt_after_save):
                    with self.assertRaises(InterruptedError):
                        training.train_classifier(
                            1,
                            "fixture",
                            variant="identity",
                            num_epochs=2,
                            batch_size=4,
                            device="cpu",
                        )
                resumed = training.train_classifier(
                    1,
                    "fixture",
                    variant="identity",
                    num_epochs=2,
                    batch_size=4,
                    device="cpu",
                    resume=True,
                )
            self.assertEqual(reference["runs"], resumed["runs"])
            left = pd.read_csv(
                next(Path(reference["directories"]["prediction_dir"]).glob("*_test_prediction.csv"))
            )
            right = pd.read_csv(
                next(Path(resumed["directories"]["prediction_dir"]).glob("*_test_prediction.csv"))
            )
            np.testing.assert_allclose(
                left[list(PROBABILITY_COLUMNS)],
                right[list(PROBABILITY_COLUMNS)],
                atol=0,
                rtol=0,
            )

    def test_summary_and_paired_probability_attribution(self):
        import ppb_training as training
        import experiment_config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graphs, smiles, labels = fixture(root)
            with (
                patch.object(training, "PROJECT_ROOT", root),
                patch.object(experiment_config, "PROJECT_ROOT", root),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = training.train_classifier(
                    2,
                    "fixture",
                    variant="identity",
                    num_epochs=1,
                    batch_size=4,
                    device="cpu",
                )
                context = resolve_run_context(result["directories"]["model_dir"])
                fragment_dir = context["prediction_dir"] / "brics"
                fragment_dir.mkdir()
                for seed in (1, 2):
                    for suffix in ("train", "val", "test"):
                        source = (
                            context["prediction_dir"]
                            / f"{context['graph_task_name']}_mol_{seed}_{suffix}_prediction.csv"
                        )
                        frame = pd.read_csv(source)
                        # Controlled synthetic masked predictions with known paired changes.
                        frame["prob_0"] += 0.05
                        frame["prob_3"] -= 0.05
                        frame["pred"] -= 0.15
                        frame["fragment_smiles"] = "CC"
                        frame["mask_key"] = "0,1"
                        frame.to_csv(
                            fragment_dir
                            / f"{context['graph_task_name']}_brics_{seed}_{suffix}_prediction.csv",
                            index=False,
                        )
                summarize_predictions(context, [1, 2], ["mol", "brics"])
                _, molecule = calculate_fragment_attribution(context, [1, 2], ["brics"])
                effect = pd.read_csv(
                    context["attribution_dir"] / "fixture_brics_attribution_summary.csv"
                )
                np.testing.assert_allclose(effect["attribution"], 0.15, atol=1e-7)
                np.testing.assert_allclose(effect["delta_prob_3"], 0.05, atol=1e-7)
                self.assertTrue((effect["effect_quantity"] == "expected_grade_change").all())
                core_dir = context["prediction_dir"] / "core_r"
                core_dir.mkdir()
                for seed in (1, 2):
                    for suffix, group in (
                        ("train", "training"),
                        ("valid", "valid"),
                        ("test", "test"),
                    ):
                        selected = molecule[molecule["group"] == group]
                        frame = selected[["smiles"]].copy()
                        frame["pred"] = selected[f"pred_{seed}"] - 0.15
                        for column in PROBABILITY_COLUMNS:
                            frame[column] = selected[f"{column}_seed_{seed}"]
                        (
                            frame["core_id"],
                            frame["core_smiles"],
                            frame["site"],
                            frame["r_smiles"],
                        ) = "core", "CC", "R1", "C"
                        frame["r_atom_count"], frame["core_atom_count"] = 1, 2
                        frame.to_csv(
                            core_dir
                            / f"{context['graph_task_name']}_core_r_{seed}_{suffix}_prediction.csv",
                            index=False,
                        )
                calculate_core_r_attribution(context, [1, 2], molecule)
                core_effect = pd.read_csv(
                    context["attribution_dir"] / "fixture_core_r_attribution_summary.csv"
                )
                np.testing.assert_allclose(core_effect["attribution_mean"], 0.15, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
