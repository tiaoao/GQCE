"""Real RBS dynamics restricted exactly to a fixed Hamming-weight sector.

RBS(theta) rotates (|01>, |10>) by [[cos, sin], [-sin, cos]].
Matrix exponentials act on sums of generators; they are not arbitrary
ordered products of edge gates. This module performs classical simulation.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import torch
from torch import nn


@lru_cache(maxsize=32)
def occupation_basis(n_qubits, excitations):
    """Immutable k-subsets, with no amplitudes outside the chosen sector."""
    if type(n_qubits) is not int or type(excitations) is not int:
        raise TypeError("n_qubits and excitations must be integers")
    if not 1 <= excitations <= n_qubits:
        raise ValueError("require 1 <= excitations <= n_qubits")
    return tuple(combinations(range(n_qubits), excitations))


@lru_cache(maxsize=32)
def rotation_layout(n_atoms, excitations):
    """Indices for oriented RBS generators in two channels per atom.

    For A_pq = |01><10| - |10><01|, source occupies p and target occupies q.
    Each undirected atom pair uses A_iA,jB + A_jA,iB. Thus exchanging atom
    endpoints permutes the two terms rather than reversing their signs.
    """
    states = occupation_basis(2 * n_atoms, excitations)
    index = {state: position for position, state in enumerate(states)}
    atom_pairs = tuple(combinations(range(n_atoms), 2))

    def exchanges(mode_pairs):
        result = []
        for coefficient, pairs in enumerate(mode_pairs):
            for p, q in pairs:
                for source, state in enumerate(states):
                    if p in state and q not in state:
                        target = tuple(sorted((set(state) - {p}) | {q}))
                        result.append((source, index[target], coefficient))
        return tuple(result)

    node = exchanges([((2 * i, 2 * i + 1),) for i in range(n_atoms)])
    edge = exchanges([((2 * i, 2 * j + 1), (2 * j, 2 * i + 1)) for i, j in atom_pairs])
    return states, atom_pairs, node, edge


def bounded_generator(generator):
    """Scale a real skew matrix by an upper bound on its spectral norm."""
    scale = generator.abs().sum(-1).amax(-1).clamp_min(1)
    return generator / scale[..., None, None]


@dataclass(frozen=True)
class CircuitResult:
    probabilities: torch.Tensor
    amplitudes: torch.Tensor | None


@dataclass(frozen=True)
class NodeRotations:
    """Normalized coefficients and disjoint state pairs for each atomic RBS.

    Different atoms act on disjoint qubits and commute. Their exact product
    equals exp(alpha * K_N); no time discretization is introduced.
    """

    coefficients: torch.Tensor
    pairs: tuple

    def apply(self, state, alpha, probabilities=False):
        for atom, (source, target) in enumerate(self.pairs):
            angle = alpha * self.coefficients[:, atom : atom + 1]
            cosine, sine = angle.cos(), angle.sin()
            left, right = state[:, source], state[:, target]
            if probabilities:
                # For disjoint atomic gates the full transition kernel factors:
                # |product_i U_i|^2 = product_i |U_i|^2, also within H_k.
                cosine, sine = cosine.square(), sine.square()
                new_left = cosine * left + sine * right
                new_right = sine * left + cosine * right
            else:
                new_left = cosine * left - sine * right
                new_right = sine * left + cosine * right
            state = state.index_copy(1, source, new_left).index_copy(1, target, new_right)
        return state


def evolve_nodes(state, generator, angle, probabilities=False):
    if isinstance(generator, NodeRotations):
        return generator.apply(state, angle, probabilities)
    unitary = torch.matrix_exp(angle * generator)
    if probabilities:
        unitary = unitary.square()
    return (unitary @ state.unsqueeze(-1)).squeeze(-1)


class FixedExcitationCircuit(nn.Module):
    """Alternate atom-channel and bond RBS generators with shared coefficients.

    quantum: maintain signed amplitudes throughout the circuit.
    dephased: after each operation replace the density matrix by its diagonal.
              The first operation acts on the same pure initial state; subsequent
              steps propagate probabilities with the exact kernel U.square().
    identity: bypass evolution, retaining the same initial state and readout.
    """

    OPERATORS = ("quantum", "dephased", "identity")

    def __init__(self, n_layers=2, operator="quantum", trainable_schedule=True):
        super().__init__()
        if type(n_layers) is not int or n_layers < 1:
            raise ValueError("n_layers must be a positive integer")
        if operator not in self.OPERATORS:
            raise ValueError(f"Unknown circuit operator: {operator}")
        self.n_layers, self.operator = n_layers, operator
        if operator != "identity":
            initial = torch.full((n_layers, 2), math.atanh(1 / (n_layers * math.pi)))
            if trainable_schedule:
                self.schedule = nn.Parameter(initial)
            else:
                self.register_buffer("schedule", initial)

    @staticmethod
    def coherent_state(initial, node_generator, edge_generator, schedule):
        """Functional evolution, also used for QFIM and gradient diagnostics."""
        state = initial
        for alpha, beta in math.pi * schedule.tanh():
            state = evolve_nodes(state, node_generator, alpha)
            state = (torch.matrix_exp(beta * edge_generator) @ state.unsqueeze(-1)).squeeze(-1)
        return state

    def forward(self, initial, node_generator=None, edge_generator=None):
        if self.operator == "identity":
            return CircuitResult(initial.square(), initial)
        if node_generator is None or edge_generator is None:
            raise ValueError("Evolution requires both RBS generators")
        if self.operator == "quantum":
            state = self.coherent_state(initial, node_generator, edge_generator, self.schedule)
            return CircuitResult(state.square(), state)
        probabilities = None
        for alpha, beta in math.pi * self.schedule.tanh():
            if probabilities is None:
                probabilities = evolve_nodes(initial, node_generator, alpha).square()
            else:
                probabilities = evolve_nodes(probabilities, node_generator, alpha, True)
            edge_unitary = torch.matrix_exp(beta * edge_generator)
            probabilities = (edge_unitary.square() @ probabilities.unsqueeze(-1)).squeeze(-1)
        return CircuitResult(probabilities, None)


def state_qfim(state_function, parameters):
    """QFIM for one real pure state, including the projection term.

    The rank describes local state sensitivity, not prediction accuracy or
    global controllability. It concerns only the supplied parameters.
    """
    if parameters.dtype != torch.float64:
        raise TypeError("Use float64 for QFIM diagnostics")
    state = state_function(parameters)
    if state.ndim != 1 or state.is_complex():
        raise ValueError("Expected one real pure-state vector")
    jacobian = torch.autograd.functional.jacobian(state_function, parameters)
    jacobian = jacobian.reshape(state.numel(), parameters.numel())
    projection = state @ jacobian
    qfim = 4 * (jacobian.T @ jacobian - torch.outer(projection, projection))
    return (qfim + qfim.T) / 2
