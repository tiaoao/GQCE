"""Inspect one rooted molecular RBS circuit; outputs diagnostics, not task metrics."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import torch

from build_data import build_molecular_graph
from fixed_excitation import FixedExcitationCircuit, CircuitResult, state_qfim
from gqce_model import GQCE
from graph_utils import set_random_seed
from model_schema import MODEL_VERSION
from local_quantum_encoder import molecular_patches
import training_defaults as defaults


def inspect_circuit(
    smiles="CCO",
    excitations=defaults.EXCITATIONS,
    layers=defaults.CIRCUIT_LAYERS,
    root=0,
    seed=17,
    min_patch_nodes=6,
    max_patch_nodes=10,
    patch_radius=defaults.PATCH_RADIUS,
    max_configurations=defaults.MAX_CONFIGURATIONS,
):
    set_random_seed(seed)
    model = (
        GQCE(
            local_qmp_excitations=excitations,
            local_qmp_layers=layers,
            local_qmp_min_patch_nodes=min_patch_nodes,
            local_qmp_max_patch_nodes=max_patch_nodes,
            patch_radius=patch_radius,
            max_configurations=max_configurations,
        )
        .double()
        .eval()
    )
    graph = build_molecular_graph(smiles, [])
    if not 0 <= root < graph.num_nodes():
        raise ValueError("root is outside the molecular graph")
    source, target = graph.edges()
    bonds = tuple(
        sorted(
            {
                (min(i, j), max(i, j), kind)
                for i, j, kind in zip(
                    source.tolist(), target.tolist(), graph.edata["edge"].tolist()
                )
            }
        )
    )
    _, nodes, local_bonds = molecular_patches(
        graph.num_nodes(), bonds, min_patch_nodes, max_patch_nodes, patch_radius
    )[root]
    if 2 * len(nodes) < excitations:
        raise ValueError(
            "This root uses the atom-only fallback; choose a larger component or smaller k"
        )
    pairs = {pair: index for index, pair in enumerate(combinations(range(len(nodes)), 2))}
    relations = torch.full((1, len(pairs)), -1, dtype=torch.long)
    for i, j, kind in local_bonds:
        relations[0, pairs[(i, j)]] = kind
    encoder = model.graph_encoder
    features = model.atom_encoder(graph.ndata["node"].double()[list(nodes)]).unsqueeze(0).detach()
    initial, node, edge = (value.detach() for value in encoder.prepare_patch(features, relations))
    parameters = encoder.circuit.schedule.detach()

    def state_function(schedule):
        return FixedExcitationCircuit.coherent_state(initial, node, edge, schedule)[0]

    qfim = state_qfim(state_function, parameters)

    def readout_function(schedule):
        state = state_function(schedule).unsqueeze(0)
        return encoder.observable_features(features, CircuitResult(state.square(), state))[0]

    jacobian = torch.autograd.functional.jacobian(readout_function, parameters).reshape(
        -1, parameters.numel()
    )
    state = state_function(parameters)
    incidence = encoder._basis(len(nodes), features)[0]
    rank_options = dict(atol=1e-9, rtol=1e-7)
    return dict(
        model_version=MODEL_VERSION,
        smiles=smiles,
        root=root,
        seed=seed,
        patch_atoms=len(nodes),
        qubits=2 * len(nodes),
        excitations=excitations,
        layers=layers,
        message_passing_rounds=model.message_passing_rounds,
        inspected_message_passing_round=1,
        sector_dimension=state.numel(),
        norm_error=abs(state.square().sum().item() - 1),
        total_occupation=(state.square() @ incidence).sum().item(),
        node_skew_error=(node + node.transpose(-1, -2)).abs().max().item(),
        edge_skew_error=(edge + edge.transpose(-1, -2)).abs().max().item(),
        schedule_angles=(torch.pi * parameters.tanh()).tolist(),
        qfim_eigenvalues=torch.linalg.eigvalsh(qfim).detach().tolist(),
        qfim_rank=int(torch.linalg.matrix_rank(qfim, **rank_options)),
        observable_jacobian_singular_values=torch.linalg.svdvals(jacobian).detach().tolist(),
        observable_jacobian_rank=int(torch.linalg.matrix_rank(jacobian, **rank_options)),
        rank_tolerances=rank_options,
        graph_coverage=encoder.patch_statistics(graph, graph.edata["edge"]),
        scope=(
            "One first-round rooted circuit at random initialization; does not diagnose the full recurrent graph model. "
            "QFIM eigenvalues and Jacobian singular values have different scales: numerical ranks cannot be compared directly."
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles", default="CCO")
    parser.add_argument(
        "--excitations", type=int, choices=[1, 2, 3, 4], default=defaults.EXCITATIONS
    )
    parser.add_argument("--layers", type=int, default=defaults.CIRCUIT_LAYERS)
    parser.add_argument("--root", type=int, default=0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--min_patch_nodes", type=int, default=6)
    parser.add_argument("--max_patch_nodes", type=int, default=10)
    parser.add_argument("--patch_radius", type=int, default=defaults.PATCH_RADIUS)
    parser.add_argument("--max_configurations", type=int, default=defaults.MAX_CONFIGURATIONS)
    parser.add_argument("--output", type=Path)
    cli = parser.parse_args()
    torch.set_num_threads(1)
    report = inspect_circuit(**{key: value for key, value in vars(cli).items() if key != "output"})
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if cli.output:
        cli.output.parent.mkdir(parents=True, exist_ok=True)
        cli.output.write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
