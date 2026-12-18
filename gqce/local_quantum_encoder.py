"""Rooted molecular graph encoding with two-channel, fixed-k RBS dynamics."""

import math
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

import torch
from torch import nn

from fixed_excitation import (
    FixedExcitationCircuit,
    NodeRotations,
    rotation_layout,
)
from model_schema import NUM_BOND_RELATIONS


@lru_cache(maxsize=4096)
def molecular_patches(n_nodes, bonds, target_nodes=6, max_nodes=10, radius=4):
    """Complete distance shells and real induced bonds, with the root first.

    The full first shell is always retained, even if it exceeds the soft cap.
    Later shells are admitted whole, never truncated by atom numbering.
    Isolated atoms and disconnected components are retained, never joined.
    """
    neighbors = [set() for _ in range(n_nodes)]
    for i, j, _ in bonds:
        neighbors[i].add(j)
        neighbors[j].add(i)
    patches = []
    for center in range(n_nodes):
        included, frontier = {center}, {center}
        for distance in range(1, radius + 1):
            shell = set().union(*(neighbors[i] for i in frontier)) - included
            if not shell or (distance > 1 and len(included | shell) > max_nodes):
                break
            included |= shell
            frontier = shell
            if len(included) >= target_nodes:
                break
        nodes = (center,) + tuple(sorted(included - {center}))
        indices = {node: position for position, node in enumerate(nodes)}
        local_bonds = tuple(
            sorted(
                (min(indices[i], indices[j]), max(indices[i], indices[j]), kind)
                for i, j, kind in bonds
                if i in included and j in included
            )
        )
        patches.append((center, nodes, local_bonds))
    return tuple(patches)


def graph_patch_groups(graph, edge_types, target_nodes, max_nodes, radius):
    """Validate molecular edge types and group rooted patches by atom count."""
    if edge_types.shape != (graph.num_edges(),) or edge_types.dtype != torch.long:
        raise ValueError("Expected one int64 bond relation per edge")
    if torch.any((edge_types < 0) | (edge_types >= NUM_BOND_RELATIONS)):
        raise ValueError("Only real bond relations are accepted; rebuild legacy graph caches")
    if "cqrw" in graph.edata or "cqrw_mask" in graph.edata:
        raise ValueError("Legacy graph cache detected; rebuild bonds_v2 graphs")
    counts = graph.batch_num_nodes().tolist()
    edge_counts = graph.batch_num_edges().tolist()
    source, target = (values.detach().cpu().tolist() for values in graph.edges(order="eid"))
    kinds = edge_types.detach().cpu().tolist()
    grouped = defaultdict(list)
    node_offset = edge_offset = 0
    for n_nodes, n_edges in zip(counts, edge_counts):
        bonds = {}
        for edge in range(edge_offset, edge_offset + n_edges):
            i, j = source[edge] - node_offset, target[edge] - node_offset
            if not (0 <= i < n_nodes and 0 <= j < n_nodes) or i == j:
                raise ValueError("Invalid molecular edge or batch metadata")
            pair = tuple(sorted((i, j)))
            if pair in bonds and bonds[pair] != kinds[edge]:
                raise ValueError("Conflicting relations on the same bond")
            bonds[pair] = kinds[edge]
        topology = tuple(sorted((i, j, kind) for (i, j), kind in bonds.items()))
        for center, nodes, local_bonds in molecular_patches(
            n_nodes, topology, target_nodes, max_nodes, radius
        ):
            grouped[len(nodes)].append(
                (
                    center + node_offset,
                    tuple(i + node_offset for i in nodes),
                    local_bonds,
                )
            )
        node_offset += n_nodes
        edge_offset += n_edges
    return grouped


def _edge_token(graph):
    edge = graph.edata["edge"]
    return (edge.data_ptr(), edge._version, graph.num_nodes(), graph.num_edges())


def prepare_graph_layout(graph, target_nodes, max_nodes, radius):
    """Cache only immutable topology; never cache learned features or couplings."""
    key = (target_nodes, max_nodes, radius)
    cache = getattr(graph, "_rbs_patch_layouts", {})
    token = _edge_token(graph)
    if key not in cache or cache[key][0] != token:
        groups = graph_patch_groups(graph, graph.edata["edge"], target_nodes, max_nodes, radius)
        layouts = {}
        for size, patches in groups.items():
            centers, nodes, bonds = zip(*patches)
            pair_ids = {pair: i for i, pair in enumerate(combinations(range(size), 2))}
            relations = torch.full((len(patches), len(pair_ids)), -1, dtype=torch.long)
            for row, local_bonds in enumerate(bonds):
                for i, j, kind in local_bonds:
                    relations[row, pair_ids[(i, j)]] = kind
            layouts[size] = (
                torch.tensor(centers, dtype=torch.long),
                torch.tensor(nodes, dtype=torch.long),
                relations,
            )
        cache[key] = (token, layouts)
        graph._rbs_patch_layouts = cache
    return cache[key][1]


def batch_patch_layouts(graphs, batched):
    """Assemble precomputed molecule layouts when batching on the CPU."""
    keys = set(getattr(graphs[0], "_rbs_patch_layouts", {}))
    for graph in graphs[1:]:
        keys.intersection_update(getattr(graph, "_rbs_patch_layouts", {}))
    cache = {}
    for key in keys:
        grouped = defaultdict(list)
        offset = 0
        for graph in graphs:
            for size, (centers, nodes, relations) in prepare_graph_layout(graph, *key).items():
                grouped[size].append((centers + offset, nodes + offset, relations))
            offset += graph.num_nodes()
        layouts = {
            size: tuple(torch.cat(items) for items in zip(*parts))
            for size, parts in grouped.items()
        }
        cache[key] = (_edge_token(batched), layouts)
    if cache:
        batched._rbs_patch_layouts = cache


def transfer_patch_layouts(source, destination):
    """DGL device copies need fresh edge tokens; topology tensors remain on CPU."""
    cache = getattr(source, "_rbs_patch_layouts", {})
    destination._rbs_patch_layouts = {
        key: (_edge_token(destination), layouts)
        for key, (token, layouts) in cache.items()
        if token == _edge_token(source)
    }


class LocalRBSGraphEncoder(nn.Module):
    """Shared graph-conditioned encoding, without preceding/following RGCNs.

    k counts occupied computational channels, not atoms or molecular electrons.
    Whole-generator exponentials preserve node relabeling; ordered edge-gate
    products would require a separate symmetry and compilation analysis.
    """

    def __init__(
        self,
        node_feats=128,
        out_feats=128,
        bond_feats=16,
        excitations=2,
        n_layers=2,
        dropout=0.1,
        min_patch_nodes=6,
        max_patch_nodes=10,
        patch_radius=4,
        max_configurations=2048,
        patch_batch_size=256,
        patch_matrix_budget_mb=1024,
        operator="quantum",
        trainable_schedule=True,
        coherence_readout=True,
    ):
        super().__init__()
        for name, value in (
            ("node_feats", node_feats),
            ("out_feats", out_feats),
            ("bond_feats", bond_feats),
            ("excitations", excitations),
            ("n_layers", n_layers),
            ("min_patch_nodes", min_patch_nodes),
            ("max_patch_nodes", max_patch_nodes),
            ("patch_radius", patch_radius),
            ("max_configurations", max_configurations),
            ("patch_batch_size", patch_batch_size),
            ("patch_matrix_budget_mb", patch_matrix_budget_mb),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 1 <= excitations <= 4:
            raise ValueError("excitations must be in [1, 4]")
        if not 1 <= min_patch_nodes <= max_patch_nodes <= 10:
            raise ValueError("require 1 <= min_patch_nodes <= max_patch_nodes <= 10")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if type(coherence_readout) is not bool:
            raise TypeError("coherence_readout must be a boolean")
        self.node_feats, self.out_feats = node_feats, out_feats
        self.excitations, self.max_configurations = excitations, max_configurations
        self.min_patch_nodes, self.max_patch_nodes = min_patch_nodes, max_patch_nodes
        self.patch_radius, self.patch_batch_size = patch_radius, patch_batch_size
        self.patch_matrix_budget_mb = patch_matrix_budget_mb
        self.coherence_readout = coherence_readout
        self._tensor_cache = {}
        # Common readout is initialized before the optional evolution networks.
        self.readout = nn.Sequential(
            nn.Linear(5 * node_feats + 2, out_feats),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_feats, out_feats),
            nn.LayerNorm(out_feats),
        )
        self.circuit = FixedExcitationCircuit(n_layers, operator, trainable_schedule)
        if operator != "identity":
            self.bond_embedding = nn.Embedding(NUM_BOND_RELATIONS, bond_feats)
            self.bond_mapping = nn.Sequential(nn.Linear(bond_feats, bond_feats), nn.SiLU())
            self.node_conditioner = nn.Sequential(
                nn.Linear(2 * node_feats + 1, node_feats),
                nn.Tanh(),
                nn.Linear(node_feats, 1),
            )
            self.edge_conditioner = nn.Sequential(
                nn.Linear(3 * node_feats + bond_feats + 1, node_feats),
                nn.Tanh(),
                nn.Linear(node_feats, 1),
            )

    def _apply(self, fn):
        self._tensor_cache.clear()
        return super()._apply(fn)

    def _basis(self, n_atoms, reference):
        dimension = math.comb(2 * n_atoms, self.excitations)
        if dimension > self.max_configurations:
            raise ValueError(
                f"Patch has {n_atoms} atoms, k={self.excitations}, {dimension} configurations; "
                f"budget is {self.max_configurations}. Reduce patch size/k or explicitly "
                "increase --max_configurations. Complete first shells are never truncated."
            )
        key = (n_atoms, reference.device, reference.dtype)
        if key not in self._tensor_cache:
            states, pairs, node, edge = rotation_layout(n_atoms, self.excitations)
            incidence = reference.new_zeros(len(states), 2 * n_atoms)
            for row, state in enumerate(states):
                incidence[row, list(state)] = 1

            def indices(layout):
                return (
                    torch.tensor(layout, device=reference.device, dtype=torch.long).reshape(-1, 3).T
                )

            pair_index = (
                torch.tensor(pairs, device=reference.device, dtype=torch.long).reshape(-1, 2).T
            )
            self._tensor_cache[key] = (
                incidence,
                pair_index,
                indices(node),
                indices(edge),
            )
        return self._tensor_cache[key]

    @staticmethod
    def _generator(coefficients, transitions, dimension):
        source, target, coefficient = transitions
        # Each transition occupies a unique matrix entry. Accumulate absolute
        # row sums before materializing the dense matrix, avoiding dense abs,
        # division and their saved backward tensors (quadratic in dimension).
        values = coefficients[:, coefficient].abs()
        row_sums = coefficients.new_zeros(coefficients.shape[0], dimension)
        row_sums = row_sums.index_add(1, source, values).index_add(1, target, values)
        scale = row_sums.amax(-1).clamp_min(1)
        normalized = coefficients / scale[:, None]
        result = coefficients.new_zeros(coefficients.shape[0], dimension, dimension)
        result[:, target, source] = normalized[:, coefficient]
        result[:, source, target] = -normalized[:, coefficient]
        return result

    def prepare_patch(self, features, relations, *, exact_nodes=False):
        """Prepare a uniform Dicke state and symmetric graph-conditioned generators.

        relations is one int64 entry per unordered atom pair; -1 denotes no bond,
        which has no embedding, parameters or generator contribution.
        """
        if features.ndim != 3 or features.shape[-1] != self.node_feats:
            raise ValueError("Expected [batch, atoms, node_feats] features")
        if features.dtype not in (torch.float32, torch.float64):
            raise TypeError("Use float32 or float64 features")
        batch, n_atoms, _ = features.shape
        if self.excitations > 2 * n_atoms:
            raise ValueError("Patch has fewer computational channels than excitations")
        incidence, pairs, node_transitions, edge_transitions = self._basis(n_atoms, features)
        if relations.shape != (batch, pairs.shape[1]) or relations.dtype != torch.long:
            raise ValueError("Expected one int64 relation per unordered atom pair")
        if torch.any((relations < -1) | (relations >= NUM_BOND_RELATIONS)):
            raise ValueError("Invalid bond relation")
        initial = features.new_full((batch, incidence.shape[0]), 1 / math.sqrt(incidence.shape[0]))
        if self.circuit.operator == "identity":
            return initial, None, None
        root = features[:, :1].expand(-1, n_atoms, -1)
        root_mark = features.new_zeros(batch, n_atoms, 1)
        root_mark[:, 0] = 1
        node_coefficients = (
            self.node_conditioner(torch.cat((features, root, root_mark), -1)).squeeze(-1).tanh()
        )
        left, right = features[:, pairs[0]], features[:, pairs[1]]
        real_bonds = relations >= 0
        bonds = features.new_zeros(batch, pairs.shape[1], self.bond_embedding.embedding_dim)
        # Only actual bonds are passed through the shared bond mapping.
        bonds[real_bonds] = self.bond_mapping(self.bond_embedding(relations[real_bonds]))
        edge_input = torch.cat(
            (
                left + right,
                (left - right).abs(),
                features[:, :1].expand(-1, pairs.shape[1], -1),
                bonds,
                root_mark[:, pairs[0]] + root_mark[:, pairs[1]],
            ),
            -1,
        )
        edge_coefficients = self.edge_conditioner(edge_input).squeeze(-1).tanh() * real_bonds
        if exact_nodes:
            source, target, atoms = node_transitions
            row_sums = features.new_zeros(batch, incidence.shape[0])
            values = node_coefficients[:, atoms].abs()
            row_sums = row_sums.index_add(1, source, values).index_add(1, target, values)
            scale = row_sums.amax(-1).clamp_min(1)
            key = ("node_pairs", n_atoms, features.device)
            if key not in self._tensor_cache:
                self._tensor_cache[key] = tuple(
                    (source[atoms == i], target[atoms == i]) for i in range(n_atoms)
                )
            node = NodeRotations(node_coefficients / scale[:, None], self._tensor_cache[key])
        else:
            # Dense reference is retained for independent physics/QFIM diagnostics.
            node = self._generator(node_coefficients, node_transitions, incidence.shape[0])
        return (
            initial,
            node,
            self._generator(edge_coefficients, edge_transitions, incidence.shape[0]),
        )

    def observable_features(self, features, result):
        """Center, two occupation channels, rooted joint occupation and coherence."""
        batch, n_atoms, _ = features.shape
        incidence, _, node_transitions, _ = self._basis(n_atoms, features)
        occupation = (result.probabilities @ incidence).reshape(batch, n_atoms, 2)
        marginal_a = (occupation[..., :1] * features).sum(1) / self.excitations
        marginal_b = (occupation[..., 1:] * features).sum(1) / self.excitations
        atom_incidence = incidence.reshape(-1, n_atoms, 2).sum(-1)
        joint = (result.probabilities * atom_incidence[:, 0]) @ atom_incidence
        joint = joint * (torch.arange(n_atoms, device=features.device) != 0)
        pair = (
            (joint.unsqueeze(-1) * features).sum(1) / (self.excitations * (self.excitations - 1))
            if self.excitations > 1
            else torch.zeros_like(marginal_a)
        )
        coherence = features.new_zeros(batch, n_atoms)
        if result.amplitudes is not None and self.coherence_readout:
            source, target, atoms = node_transitions
            cross = 2 * result.amplitudes[:, source] * result.amplitudes[:, target]
            coherence = coherence.index_add(1, atoms, cross)
        coherent = (coherence.unsqueeze(-1) * features).sum(1) / self.excitations
        return torch.cat(
            (features[:, 0], marginal_a, marginal_b, pair, coherent, occupation[:, 0]),
            -1,
        )

    def patch_statistics(self, graph, edge_types):
        groups = self.prepare_graph(graph)
        sizes = {str(size): len(layout[0]) for size, layout in sorted(groups.items())}
        infeasible = sum(
            len(layout[0]) for size, layout in groups.items() if 2 * size < self.excitations
        )
        degenerate = sum(
            len(layout[0]) for size, layout in groups.items() if 2 * size == self.excitations
        )
        dimensions = [
            math.comb(2 * size, self.excitations) for size in groups if 2 * size >= self.excitations
        ]
        return dict(
            roots=graph.num_nodes(),
            patch_sizes=sizes,
            infeasible_roots=infeasible,
            one_dimensional_roots=degenerate,
            max_dimension=max(dimensions, default=0),
        )

    def prepare_graph(self, graph):
        return prepare_graph_layout(
            graph, self.min_patch_nodes, self.max_patch_nodes, self.patch_radius
        )

    def _chunk_size(self, dimension, reference):
        # Approximate matrix-exponential workspace, not a bound on all saved
        # backward tensors. The budget and batch cap can both be tuned explicitly.
        budget = self.patch_matrix_budget_mb * 1024**2
        if reference.is_cuda:
            free, _ = torch.cuda.mem_get_info(reference.device)
            budget = min(budget, int(free * 0.15))
        else:
            budget = min(budget, 32 * 1024**2)
        per_patch = 8 * dimension**2 * reference.element_size()
        return min(self.patch_batch_size, max(1, budget // per_patch))

    def forward(self, graph, node_features, edge_types):
        if node_features.shape != (graph.num_nodes(), self.node_feats):
            raise ValueError("Node feature shape does not match the graph")
        if edge_types.data_ptr() != graph.edata["edge"].data_ptr() and not torch.equal(
            edge_types, graph.edata["edge"].long()
        ):
            raise ValueError("Bond relations disagree with the graph topology cache")
        groups = self.prepare_graph(graph)
        indices, outputs = [], []
        for n_atoms, layout in groups.items():
            centers, nodes, relations = (item.to(node_features.device) for item in layout)
            if 2 * n_atoms < self.excitations:
                # Empty sectors have an explicit atom-only fallback; every root
                # remains represented. Coverage is exposed by patch_statistics.
                fallback = node_features.new_zeros(len(centers), 5 * self.node_feats + 2)
                fallback[:, : self.node_feats] = node_features[centers]
                indices.append(centers)
                outputs.append(self.readout(fallback))
                continue
            dimension = self._basis(n_atoms, node_features)[0].shape[0]
            chunk = self._chunk_size(dimension, node_features)
            for start in range(0, len(centers), chunk):
                features = node_features[nodes[start : start + chunk]]
                result = self.circuit(
                    *self.prepare_patch(
                        features, relations[start : start + chunk], exact_nodes=True
                    )
                )
                indices.append(centers[start : start + chunk])
                outputs.append(self.readout(self.observable_features(features, result)))
        centers = torch.cat(indices)
        return node_features.new_zeros(graph.num_nodes(), self.out_feats).index_copy(
            0, centers, torch.cat(outputs, 0)
        )
