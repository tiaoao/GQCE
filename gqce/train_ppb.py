import argparse
import os

from experiment_config import ABLATION_VARIANTS
from ppb_task import HEAD_TYPES
import training_defaults as defaults


def _fix_thread_env(name, default="1"):
    value = os.environ.get(name)
    try:
        if value is None or int(value) < 1:
            raise ValueError
    except (TypeError, ValueError):
        os.environ[name] = default


def build_parser(include_resume=True):
    parser = argparse.ArgumentParser(
        description="Train GQCE for PPB four-grade classification with a local RBS graph encoder"
    )
    parser.add_argument("--task_name", required=True, help="dataset/task name")
    parser.add_argument(
        "--split_type",
        default="random",
        choices=["random", "scaffold"],
        help="dataset split used by the prebuilt graph files",
    )
    parser.add_argument(
        "--times",
        type=int,
        default=1,
        help=("number of independent runs; random seeds follow 2022, 2032, 2042, ..."),
    )
    parser.add_argument("--num_epochs", type=int, default=400)
    parser.add_argument(
        "--epoch_budget",
        type=int,
        default=None,
        help="Pause at this cumulative epoch; keep num_epochs unchanged on resume",
    )
    parser.add_argument(
        "--min_train_epochs",
        type=int,
        default=0,
        help="Disable individual early stopping before this epoch",
    )
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=defaults.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument(
        "--validation_only", action="store_true", help="Do not evaluate/export test predictions"
    )
    defaults.add_recipe_arguments(parser)
    parser.add_argument(
        "--variant",
        default="quantum",
        choices=tuple(ABLATION_VARIANTS),
        help="quantum/dephased/identity encoder or independent three-layer RGCN",
    )
    if include_resume:
        parser.add_argument("--resume", action="store_true")
    parser.add_argument("--benchmark_manifest", default=None)
    parser.add_argument("--benchmark_case", default=None)
    parser.add_argument("--lr_stage_patience", type=int, default=defaults.LR_STAGE_PATIENCE)
    parser.add_argument("--lr_min_delta", type=float, default=1e-4)
    parser.add_argument("--lr_stages", type=float, nargs="+", default=None)
    staged_group = parser.add_mutually_exclusive_group()
    staged_group.add_argument("--staged_lr", dest="staged_lr", action="store_true")
    staged_group.add_argument("--no_staged_lr", dest="staged_lr", action="store_false")
    parser.set_defaults(staged_lr=None)
    parser.add_argument(
        "--excitations", type=int, choices=[1, 2, 3, 4], default=defaults.EXCITATIONS
    )
    parser.add_argument("--qmp_layers", type=int, default=defaults.CIRCUIT_LAYERS)
    parser.add_argument("--min_patch_nodes", type=int, default=6)
    parser.add_argument("--max_patch_nodes", type=int, default=10)
    parser.add_argument("--patch_batch_size", type=int, default=defaults.PATCH_BATCH_SIZE)
    parser.add_argument("--patch_radius", type=int, default=defaults.PATCH_RADIUS)
    parser.add_argument("--max_configurations", type=int, default=defaults.MAX_CONFIGURATIONS)
    parser.add_argument(
        "--no_coherence_readout",
        dest="coherence_readout",
        action="store_false",
        help="Use only occupation statistics, with a zero-padded coherence channel",
    )
    parser.add_argument("--fixed_schedule", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--head_type",
        choices=HEAD_TYPES,
        required=True,
        help="Explicitly choose the classification experiment; no automatic head selection",
    )
    parser.add_argument(
        "--class_weight", choices=defaults.CLASS_WEIGHTS, default=defaults.CLASS_WEIGHT
    )

    return parser


if __name__ == "__main__":
    _fix_thread_env("OMP_NUM_THREADS")
    _fix_thread_env("MKL_NUM_THREADS")
    cli = build_parser().parse_args()

    from ppb_training import train_classifier

    print("[task] {}".format(cli.task_name))
    train_classifier(
        times=cli.times,
        task_name=cli.task_name,
        split_type=cli.split_type,
        num_epochs=cli.num_epochs,
        epoch_budget=cli.epoch_budget,
        min_train_epochs=cli.min_train_epochs,
        patience=cli.patience,
        batch_size=cli.batch_size,
        variant=cli.variant,
        excitations=cli.excitations,
        qmp_layers=cli.qmp_layers,
        min_patch_nodes=cli.min_patch_nodes,
        max_patch_nodes=cli.max_patch_nodes,
        patch_batch_size=cli.patch_batch_size,
        fixed_schedule=cli.fixed_schedule,
        patch_radius=cli.patch_radius,
        max_configurations=cli.max_configurations,
        coherence_readout=cli.coherence_readout,
        device=cli.device,
        resume=cli.resume,
        staged_lr=cli.staged_lr,
        lr_stage_patience=cli.lr_stage_patience,
        lr_min_delta=cli.lr_min_delta,
        lr_stages=cli.lr_stages,
        head_type=cli.head_type,
        class_weight=cli.class_weight,
        benchmark_manifest=cli.benchmark_manifest,
        benchmark_case=cli.benchmark_case,
        seed=cli.seed,
        evaluate_test=not cli.validation_only,
        **{key: getattr(cli, key) for key in defaults.RECIPE_KEYS},
    )
