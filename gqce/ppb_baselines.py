"""Explicit molecular baselines for the PPB classification suite.

MPNN, D-MPNN and Nested-MPNN are documented implementations for this dataset,
not imports of published benchmark scores. AttentiveFP uses DGL-LifeSci's
official GNN and graph attention readout. Every model consumes the same cached
40 atom features and 64 categorical chemical-bond relations.
"""

from itertools import combinations

import dgl
import torch
from torch import nn
from torch.nn import functional as F

from gqce_model import BaseGNN, GQCE, RGCN
from model_schema import NUM_BOND_RELATIONS
from prediction_head import PPBPredictionHead
from local_quantum_encoder import prepare_graph_layout


class AtomMessages(nn.Module):
    """Sum MLP(h_sender,h_receiver,bond), followed by a shared GRU update."""

    def __init__(self, width, bond_width, steps, dropout):
        super().__init__()
        self.steps = steps
        self.bonds = nn.Embedding(NUM_BOND_RELATIONS, bond_width)
        self.message = nn.Sequential(
            nn.Linear(2 * width + bond_width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.update = nn.GRUCell(width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, graph, state, edge_types):
        src, dst = graph.edges(order="eid")
        edge = self.bonds(edge_types)
        for _ in range(self.steps):
            messages = self.message(torch.cat((state[src], state[dst], edge), -1))
            aggregate = torch.zeros_like(state).index_add(0, dst, messages)
            state = self.norm(self.update(self.dropout(aggregate), state))
        return state


class MolecularMPNN(BaseGNN):
    def __init__(self, width=128, depth=3, bond_width=16, dropout=0.1):
        super().__init__(width)
        self.atom_encoder = nn.Sequential(
            nn.Linear(40, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.messages = AtomMessages(width, bond_width, depth, dropout)

    def encode_nodes(self, graph, node_features, edge_types):
        return self.messages(graph, self.atom_encoder(node_features), edge_types)


def reverse_edges(graph):
    """Find reverse edge IDs independently of graph edge ordering."""
    src, dst = graph.edges(order="eid")
    if not len(src):
        return src
    keys = src * graph.num_nodes() + dst
    sorted_keys, order = keys.sort()
    if len(torch.unique(keys)) != len(keys) or torch.any(src == dst):
        raise ValueError("D-MPNN requires a simple bidirected molecular graph")
    positions = torch.searchsorted(sorted_keys, dst * graph.num_nodes() + src)
    if torch.any(positions >= len(keys)):
        raise ValueError("A chemical bond is missing its reverse edge")
    reverse = order[positions]
    if not torch.equal(keys[reverse], dst * graph.num_nodes() + src):
        raise ValueError("A chemical bond is missing its reverse edge")
    return reverse


class DirectedMPNN(BaseGNN):
    """Directed bond states; exclude the immediate reverse bond at each update.

    The molecule remains undirected. Atom/bond features and the sum/mean graph
    readout are harmonized with this project, rather than claiming a Chemprop
    default reproduction with its different featurizer and descriptor options.
    """

    def __init__(self, width=128, depth=3, bond_width=16, dropout=0.1):
        super().__init__(width)
        self.depth = depth
        self.bonds = nn.Embedding(NUM_BOND_RELATIONS, bond_width)
        self.edge_input = nn.Linear(40 + bond_width, width)
        self.edge_update = nn.Linear(width, width, bias=False)
        self.atom_output = nn.Linear(40 + width, width)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def aggregate(graph, states):
        src, dst = graph.edges(order="eid")
        incoming = states.new_zeros(graph.num_nodes(), states.shape[-1]).index_add(0, dst, states)
        return incoming[src] - states[reverse_edges(graph)]

    def encode_nodes(self, graph, node_features, edge_types):
        src, dst = graph.edges(order="eid")
        initial = F.relu(self.edge_input(torch.cat((node_features[src], self.bonds(edge_types)), -1)))
        state = initial
        for _ in range(self.depth - 1):
            state = self.dropout(F.relu(initial + self.edge_update(self.aggregate(graph, state))))
        incoming = state.new_zeros(graph.num_nodes(), state.shape[-1]).index_add(0, dst, state)
        return self.dropout(F.relu(self.atom_output(torch.cat((node_features, incoming), -1))))


class AttentiveFP(nn.Module):
    """Official DGL-LifeSci atom attention + attentive molecular readout."""

    local_qmp = None

    def __init__(self, width=128, depth=3, dropout=0.1):
        super().__init__()
        from dgllife.model.gnn import AttentiveFPGNN
        from dgllife.model.readout import AttentiveFPReadout

        self.gnn = AttentiveFPGNN(40, NUM_BOND_RELATIONS, depth, width, dropout)
        self.readout = AttentiveFPReadout(width, num_timesteps=2, dropout=dropout)
        self.classical_head = PPBPredictionHead(width, hidden_feats=128, projection_dropout=0.1,
                                               head_type="softmax")

    def forward(self, graph, node_features, edge_types, pooling_mask, return_raw_prediction=False):
        if not torch.all(pooling_mask == 1):
            raise ValueError("The external AttentiveFP benchmark expects complete molecules")
        edge = F.one_hot(edge_types, NUM_BOND_RELATIONS).to(node_features.dtype)
        states = self.gnn(graph, node_features, edge)
        representation = self.readout(graph, states)
        return self.classical_head(representation, return_logits=return_raw_prediction), pooling_mask


class RootedPatchMPNN(nn.Module):
    """Root-marked induced-subgraph MPNN, with nested root/sum/mean pooling.

    For local_mpnn the exact same distance-shell/soft-cap selector as GQCE is
    used. For ngnn, all atoms within h hops are retained, with no size cap.
    Neither learned node states nor their computation graphs are cached.
    """

    def __init__(self, node_width, hidden, depth, bond_width, dropout, target, maximum, radius):
        super().__init__()
        self.min_patch_nodes, self.max_patch_nodes, self.patch_radius = target, maximum, radius
        self.root_input = nn.Linear(node_width + 1, hidden)
        self.messages = AtomMessages(hidden, bond_width, depth, dropout)
        self.readout = nn.Sequential(
            nn.Linear(node_width + 3 * hidden, node_width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(node_width, node_width), nn.LayerNorm(node_width),
        )

    def prepare_graph(self, graph):
        return prepare_graph_layout(graph, self.min_patch_nodes, self.max_patch_nodes,
                                    self.patch_radius)

    def forward(self, graph, node_features, edge_types):
        centers_all, outputs = [], []
        for size, layout in self.prepare_graph(graph).items():
            centers, nodes, relations = (item.to(node_features.device) for item in layout)
            pairs = torch.tensor(list(combinations(range(size), 2)), device=node_features.device,
                                 dtype=torch.long).reshape(-1, 2)
            # Bound memory by number of roots, without selecting or truncating atoms.
            for start in range(0, len(centers), 128):
                idx = nodes[start:start + 128]
                rel = relations[start:start + 128]
                batch = len(idx)
                marks = node_features.new_zeros(batch, size, 1)
                marks[:, 0] = 1
                state = F.silu(self.root_input(torch.cat((node_features[idx], marks), -1)))
                row, column = (rel >= 0).nonzero(as_tuple=True)
                left = row * size + pairs[column, 0]
                right = row * size + pairs[column, 1]
                subgraph = dgl.graph((torch.cat((left, right)), torch.cat((right, left))),
                                     num_nodes=batch * size, device=node_features.device)
                kinds = torch.cat((rel[row, column], rel[row, column]))
                encoded = self.messages(subgraph, state.reshape(batch * size, -1), kinds)
                encoded = encoded.reshape(batch, size, -1)
                root = centers[start:start + batch]
                pooled = torch.cat((node_features[root], encoded[:, 0], encoded.sum(1),
                                    encoded.mean(1)), -1)
                centers_all.append(root)
                outputs.append(self.readout(pooled))
        return torch.zeros_like(node_features).index_copy(0, torch.cat(centers_all),
                                                          torch.cat(outputs))


class NestedMPNN(MolecularMPNN):
    """A Nested GNN instantiation: root-marked h-hop subgraphs, MPNN base GNN."""

    def __init__(self, width=128, depth=3, bond_width=16, dropout=0.1, radius=2):
        super().__init__(width, depth, bond_width, dropout)
        del self.messages
        self.patch_encoder = RootedPatchMPNN(width, width, depth, bond_width, dropout,
                                            10**9, 10**9, radius)

    def encode_nodes(self, graph, node_features, edge_types):
        return self.patch_encoder(graph, self.atom_encoder(node_features), edge_types)


def build_comparison_model(method, settings):
    width, depth = settings["width"], settings["mpnn_depth"]
    shared = dict(width=width, depth=depth, bond_width=16, dropout=0.1)
    if method == "mpnn":
        return MolecularMPNN(**shared)
    if method == "dmpnn":
        return DirectedMPNN(**shared)
    if method == "attentivefp":
        return AttentiveFP(width, depth)
    if method == "ngnn":
        return NestedMPNN(**shared, radius=settings["ngnn_radius"])
    if method == "rgcn":
        return RGCN(40, [64, 64, width])
    if method not in ("gqce", "identity", "local_mpnn", "dephased"):
        raise ValueError(f"Unknown graph comparison: {method}")
    model = GQCE(
        atom_hidden_feats=width, node_out_feats=width,
        local_operator="quantum" if method == "gqce" else "identity" if method == "local_mpnn" else method,
        local_qmp_excitations=settings["excitations"], local_qmp_layers=settings["qmp_layers"],
        message_passing_rounds=settings["rounds"],
        local_qmp_min_patch_nodes=settings["min_patch_nodes"],
        local_qmp_max_patch_nodes=settings["max_patch_nodes"], patch_radius=settings["patch_radius"],
        max_configurations=settings["max_configurations"],
        patch_batch_size=settings["patch_batch_size"],
        patch_matrix_budget_mb=settings["patch_matrix_budget_mb"],
    )
    if method == "local_mpnn":
        model.graph_encoder = RootedPatchMPNN(
            width, settings["local_hidden"], depth, 16, 0.1, settings["min_patch_nodes"],
            settings["max_patch_nodes"], settings["patch_radius"],
        )
    return model


def prepare_model_graph(model, graph):
    encoder = model.local_qmp or getattr(model, "patch_encoder", None)
    if encoder is not None:
        encoder.prepare_graph(graph)
