import torch.nn.functional as F
from dgl.nn.pytorch.conv import RelGraphConv
from torch import nn
import torch as th
from dgl.readout import sum_nodes

from local_quantum_encoder import LocalRBSGraphEncoder
from model_schema import NUM_BOND_RELATIONS
import training_defaults as defaults
from prediction_head import PPBPredictionHead


class MaskedSumAndMean(nn.Module):
    """Permutation-invariant pooling; fragment masks affect only this readout."""

    def forward(self, graph, features, mask):
        if mask.shape != (graph.num_nodes(), 1):
            raise ValueError("Expected one pooling mask per atom")
        if not th.isfinite(mask).all() or th.any((mask < 0) | (mask > 1)):
            raise ValueError("Pooling masks must be finite values in [0, 1]")
        with graph.local_scope():
            graph.ndata["masked_features"] = features * mask
            graph.ndata["pool_mask"] = mask
            summed = sum_nodes(graph, "masked_features")
            count = sum_nodes(graph, "pool_mask").clamp_min(1)
            return th.cat((summed, summed / count), -1), mask


class RGCNLayer(nn.Module):
    """Single layer RGCN for updating node features
    Parameters
    ----------
    in_feats : int
        Number of input atom features
    out_feats : int
        Number of output atom features
    num_rels: int
        Number of bond type
    activation : activation function
        Default to be ReLU
    loop: bool:
        Whether to use self loop
        Default to be False
    residual : bool
        Whether to use residual connection, default to be True
    batchnorm : bool
        Whether to use batch normalization on the output,
        default to be True
    rgcn_drop_out : float
        The probability for dropout. Default to be 0., i.e. no
        dropout is performed.
    """

    def __init__(
        self,
        in_feats,
        out_feats,
        num_rels=NUM_BOND_RELATIONS,
        activation=F.relu,
        loop=False,
        residual=True,
        batchnorm=True,
        rgcn_drop_out=0.5,
    ):
        super(RGCNLayer, self).__init__()

        self.activation = activation
        self.graph_conv_layer = RelGraphConv(
            in_feats,
            out_feats,
            num_rels=num_rels,
            regularizer="basis",
            num_bases=None,
            bias=True,
            activation=activation,
            self_loop=loop,
            dropout=rgcn_drop_out,
        )
        self.residual = residual
        if residual:
            self.res_connection = nn.Linear(in_feats, out_feats)

        self.bn = batchnorm
        if batchnorm:
            self.bn_layer = nn.BatchNorm1d(out_feats)

    def forward(self, bg, node_feats, etype, norm=None):
        """Update atom representations
        Parameters
        ----------
        bg : BatchedDGLGraph
            Batched DGLGraphs for processing multiple molecules in parallel
        node_feats : FloatTensor of shape (N, M1)
            * N is the total number of atoms in the batched graph
            * M1 is the input atom feature size, must match in_feats in initialization
        etype: int
            bond type
        norm: th.Tensor
            Optional edge normalizer tensor. Shape: :math:`(|E|, 1)`
        Returns
        -------
        new_feats : FloatTensor of shape (N, M2)
            * M2 is the output atom feature size, must match out_feats in initialization
        """
        new_feats = self.graph_conv_layer(bg, node_feats, etype, norm)
        if self.residual:
            res_feats = self.activation(self.res_connection(node_feats))
            new_feats = new_feats + res_feats
        if self.bn:
            if self.training and new_feats.shape[0] == 1:
                new_feats = F.batch_norm(
                    new_feats,
                    self.bn_layer.running_mean,
                    self.bn_layer.running_var,
                    self.bn_layer.weight,
                    self.bn_layer.bias,
                    training=False,
                    eps=self.bn_layer.eps,
                )
            else:
                new_feats = self.bn_layer(new_feats)
        if self.residual:
            del res_feats
        return new_feats


class BaseGNN(nn.Module):
    """Common graph readout and PPB classification head for every variant."""

    def __init__(
        self,
        out_feats,
        head_hidden_feats=defaults.HEAD_WIDTH,
        head_dropout=defaults.HEAD_DROPOUT,
        head_type="softmax",
    ):
        super().__init__()
        self.readout = MaskedSumAndMean()
        # Keep encoder initialization paired when the head changes width.
        with th.random.fork_rng(devices=[]):
            self.classical_head = PPBPredictionHead(
                2 * out_feats,
                projection_dropout=head_dropout,
                hidden_feats=head_hidden_feats,
                head_type=head_type,
            )

    @property
    def local_qmp(self):
        return None

    def encode_nodes(self, graph, node_features, edge_types):
        raise NotImplementedError

    def forward(
        self,
        graph,
        node_features,
        edge_types,
        pooling_mask,
        return_raw_prediction=False,
    ):
        if "cqrw" in graph.edata or "cqrw_mask" in graph.edata:
            raise ValueError("Legacy graph cache detected; rebuild bonds_v2 graphs")
        if th.any((edge_types < 0) | (edge_types >= NUM_BOND_RELATIONS)):
            raise ValueError("The model accepts only real chemical bond relations")
        if graph.num_nodes() == 0:
            raise ValueError("Molecular graphs must contain at least one atom")
        node_features = self.encode_nodes(graph, node_features, edge_types)
        graph_feats, weight = self.readout(graph, node_features, pooling_mask)
        return self.classical_head(graph_feats, return_logits=return_raw_prediction), weight


class RGCN(BaseGNN):
    """Independent three-layer classical baseline, with the same graph pooling."""

    def __init__(
        self,
        rgcn_node_feats,
        rgcn_hidden_feats,
        rgcn_drop_out=0.1,
        loop=True,
        head_hidden_feats=defaults.HEAD_WIDTH,
        head_dropout=defaults.HEAD_DROPOUT,
        head_type="softmax",
    ):
        if len(rgcn_hidden_feats) != 3:
            raise ValueError("The RGCN baseline requires three hidden widths")
        super().__init__(rgcn_hidden_feats[-1], head_hidden_feats, head_dropout, head_type)
        self.rgcn_gnn_layers = nn.ModuleList()
        for width in rgcn_hidden_feats:
            self.rgcn_gnn_layers.append(
                RGCNLayer(rgcn_node_feats, width, loop=loop, rgcn_drop_out=rgcn_drop_out)
            )
            rgcn_node_feats = width

    def encode_nodes(self, graph, node_features, edge_types):
        for layer in self.rgcn_gnn_layers:
            node_features = layer(graph, node_features, edge_types)
        return node_features


class GatedResidualUpdate(nn.Module):
    """Pointwise update after a complete synchronous quantum encoding round.

    sigmoid(0)=0.5 keeps both branches active initially. The gate and LayerNorm
    are round-specific; the much larger quantum encoder is shared across rounds.
    """

    def __init__(self, width):
        super().__init__()
        self.gate_logit = nn.Parameter(th.zeros(()))
        self.normalization = nn.LayerNorm(width)

    def forward(self, state, message):
        return self.normalization(state + self.gate_logit.sigmoid() * message)


class GQCE(BaseGNN):
    """Shared fixed-k encoder, synchronous residual node updates, graph readout.

    T counts classical node-update rounds; L counts coherent evolution blocks
    inside one local circuit. Each round prepares fresh local fixed-k states
    conditioned on the current node features; no quantum state is carried across
    the classical measurement/update boundary.
    """

    def __init__(
        self,
        in_feats=40,
        atom_hidden_feats=defaults.ATOM_WIDTH,
        node_out_feats=defaults.NODE_WIDTH,
        bond_hidden_feats=defaults.BOND_WIDTH,
        head_hidden_feats=defaults.HEAD_WIDTH,
        head_dropout=defaults.HEAD_DROPOUT,
        local_operator="quantum",
        local_qmp_excitations=defaults.EXCITATIONS,
        local_qmp_layers=defaults.CIRCUIT_LAYERS,
        local_qmp_dropout=0.1,
        local_qmp_min_patch_nodes=6,
        local_qmp_max_patch_nodes=10,
        patch_radius=defaults.PATCH_RADIUS,
        max_configurations=defaults.MAX_CONFIGURATIONS,
        trainable_schedule=True,
        patch_batch_size=defaults.PATCH_BATCH_SIZE,
        patch_matrix_budget_mb=defaults.PATCH_MATRIX_BUDGET_MB,
        coherence_readout=True,
        head_type="softmax",
        message_passing_rounds=defaults.MESSAGE_PASSING_ROUNDS,
    ):
        if type(message_passing_rounds) is not int or message_passing_rounds < 1:
            raise ValueError("message_passing_rounds must be a positive integer")
        super().__init__(node_out_feats, head_hidden_feats, head_dropout, head_type)
        self.message_passing_rounds = message_passing_rounds
        self.atom_encoder = nn.Sequential(
            nn.Linear(in_feats, atom_hidden_feats),
            nn.SiLU(),
            nn.Linear(atom_hidden_feats, node_out_feats),
            nn.SiLU(),
        )
        self.graph_encoder = LocalRBSGraphEncoder(
            node_feats=node_out_feats,
            out_feats=node_out_feats,
            bond_feats=bond_hidden_feats,
            excitations=local_qmp_excitations,
            n_layers=local_qmp_layers,
            dropout=local_qmp_dropout,
            min_patch_nodes=local_qmp_min_patch_nodes,
            max_patch_nodes=local_qmp_max_patch_nodes,
            patch_radius=patch_radius,
            max_configurations=max_configurations,
            operator=local_operator,
            trainable_schedule=trainable_schedule,
            patch_batch_size=patch_batch_size,
            patch_matrix_budget_mb=patch_matrix_budget_mb,
            coherence_readout=coherence_readout,
        )
        self.node_updates = nn.ModuleList(
            GatedResidualUpdate(node_out_feats) for _ in range(message_passing_rounds)
        )

    @property
    def local_qmp(self):
        return self.graph_encoder

    def encode_nodes(self, graph, node_features, edge_types):
        state = self.atom_encoder(node_features)
        for update in self.node_updates:
            # Finish every rooted patch before updating any node. The next call
            # rebuilds learned couplings from the entire updated feature tensor.
            # Do not detach: gradients must flow through both uses of the encoder.
            message = self.graph_encoder(graph, state, edge_types)
            state = update(state, message)
        return state
