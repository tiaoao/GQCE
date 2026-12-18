"""Approved common training recipe; architecture searches vary only k and L."""

ATOM_WIDTH = 128
NODE_WIDTH = 128
BOND_WIDTH = 16
HEAD_WIDTH = 128
LOCAL_DROPOUT = 0.1
HEAD_DROPOUT = 0.1
EXCITATIONS = 3
CIRCUIT_LAYERS = 2
MESSAGE_PASSING_ROUNDS = 2
BATCH_SIZE = 16
PATCH_BATCH_SIZE = 256
PATCH_MATRIX_BUDGET_MB = 1024
PATCH_RADIUS = 4
MAX_CONFIGURATIONS = 2048
LR_STAGES = (0.001, 0.0005, 0.0001)
LR_STAGE_PATIENCE = 10
WEIGHT_DECAY = 1e-4
CLASS_WEIGHT = "sqrt_balanced"
CLASS_WEIGHTS = ("none", "balanced", "sqrt_balanced")


def add_recipe_arguments(parser, dashed=False):
    """Expose the same explicit recipe in training and benchmark entry points."""

    def flag(name):
        return "--" + (name.replace("_", "-") if dashed else name)

    for name, default in (
        ("atom_hidden_feats", ATOM_WIDTH),
        ("node_out_feats", NODE_WIDTH),
        ("bond_hidden_feats", BOND_WIDTH),
        ("head_hidden_feats", HEAD_WIDTH),
    ):
        parser.add_argument(flag(name), type=int, default=default)
    for name, default in (
        ("local_qmp_dropout", LOCAL_DROPOUT),
        ("head_dropout", HEAD_DROPOUT),
        ("weight_decay", WEIGHT_DECAY),
    ):
        parser.add_argument(flag(name), type=float, default=default)
    parser.add_argument(flag("patch_matrix_budget_mb"), type=int, default=PATCH_MATRIX_BUDGET_MB)
    parser.add_argument(
        flag("message_passing_rounds"),
        type=int,
        default=MESSAGE_PASSING_ROUNDS,
        help="Synchronous node-update rounds T; distinct from circuit depth L",
    )


RECIPE_KEYS = (
    "atom_hidden_feats",
    "node_out_feats",
    "bond_hidden_feats",
    "head_hidden_feats",
    "local_qmp_dropout",
    "head_dropout",
    "weight_decay",
    "patch_matrix_budget_mb",
    "message_passing_rounds",
)

RECIPE_DEFAULTS = dict(
    zip(
        RECIPE_KEYS,
        (
            ATOM_WIDTH,
            NODE_WIDTH,
            BOND_WIDTH,
            HEAD_WIDTH,
            LOCAL_DROPOUT,
            HEAD_DROPOUT,
            WEIGHT_DECAY,
            PATCH_MATRIX_BUDGET_MB,
            MESSAGE_PASSING_ROUNDS,
        ),
    )
)
