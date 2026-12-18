"""Single model-construction contract for training and checkpoint inference."""

from model_schema import MODEL_VERSION, GRAPH_DATA_TAG
from experiment_config import ablation_variant_settings
from gqce_model import RGCN, GQCE
from ppb_task import label_contract

COMMON_KEYS = ("head_hidden_feats", "head_dropout", "head_type")
QUANTUM_KEYS = (
    "atom_hidden_feats",
    "node_out_feats",
    "bond_hidden_feats",
    "local_operator",
    "local_qmp_excitations",
    "local_qmp_layers",
    "local_qmp_dropout",
    "local_qmp_min_patch_nodes",
    "local_qmp_max_patch_nodes",
    "patch_radius",
    "max_configurations",
    "trainable_schedule",
    "patch_batch_size",
    "patch_matrix_budget_mb",
    "coherence_readout",
    "message_passing_rounds",
)


def build_model_from_run_args(args):
    if args.get("model_version") != MODEL_VERSION or args.get("graph_data_tag") != GRAPH_DATA_TAG:
        raise ValueError(
            f"Incompatible legacy model/graph schema; current implementation requires {MODEL_VERSION}. "
            "Start a new run, or use the matching old implementation for legacy checkpoints."
        )
    if args.get("target_contract") != label_contract():
        raise ValueError("Saved PPB grade boundary contract is incompatible")
    operator = ablation_variant_settings(args.get("ablation_variant"))["local_operator"]
    if args.get("local_operator") != operator:
        raise ValueError("Saved ablation variant contradicts its local operator")
    keys = COMMON_KEYS + (
        ("rgcn_hidden_feats", "rgcn_drop_out", "loop") if operator is None else QUANTUM_KEYS
    )
    missing = [key for key in ("in_feats",) + keys if key not in args]
    if missing:
        raise KeyError("Missing saved model settings: " + ", ".join(missing))
    settings = {key: args[key] for key in keys}
    if operator is None:
        return RGCN(rgcn_node_feats=args["in_feats"], **settings)
    return GQCE(in_feats=args["in_feats"], **settings)
