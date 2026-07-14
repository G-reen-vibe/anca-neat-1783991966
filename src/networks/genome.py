"""Genome + Phenotype for evolutionary neuroevolution.

This is the *shared* substrate that ANCA, classic-NEAT-style and any other
topology-evolving algorithm in this repo operate on. Keeping one genome format
makes comparisons apples-to-apples.

Genome structure (dict-of-dicts for fast lookup):
    nodes: { node_key: NodeGene }
        node_key: int (innovation-style global id)
        NodeGene: { id, type ('input'|'hidden'|'output'),
                    activation, bias, contribution=0.0, age=0 }
    connections: { conn_key: ConnGene }
        conn_key: (in_node, out_node)
        ConnGene: { in_node, out_node, weight, enabled, innovation, contribution=0.0 }

Phenotype: a simple feedforward network built by topological sort.
Forward pass is numpy-vectorized across layers.

NOTE on performance: we deliberately use plain dicts + numpy arrays rather
than PyTorch. CartPole-v1 networks are tiny (<50 nodes), so the Python overhead
of constructing a torch graph + transferring to GPU is far worse than a tight
numpy forward pass. This matters because we evaluate ~10k episodes per run.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import copy


@dataclass
class NodeGene:
    id: int
    type: str             # 'input', 'hidden', 'output'
    bias: float = 0.0
    activation: str = "tanh"
    contribution: float = 0.0    # causal attribution score (filled during eval)
    age: int = 0                  # how many generations it has survived


@dataclass
class ConnGene:
    in_node: int
    out_node: int
    weight: float
    enabled: bool = True
    innovation: int = 0
    contribution: float = 0.0


ACT_FNS = {
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(0.0, x),
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30))),
    "identity": lambda x: x,
}


class Genome:
    """A genome encoding a neural network."""

    def __init__(self, num_inputs: int, num_outputs: int, output_activation: str = "tanh"):
        self.num_inputs = num_inputs
        self.num_outputs = num_outputs
        self.output_activation = output_activation
        self.nodes: dict[int, NodeGene] = {}
        self.connections: dict[tuple[int, int], ConnGene] = {}
        self.fitness: float = 0.0
        self.behavior: Optional[np.ndarray] = None
        self._next_node_id: int = 0
        self._next_innov: int = 0
        self._init_minimal()

    def _init_minimal(self):
        """Start with no hidden nodes: fully-connected inputs -> outputs."""
        for i in range(self.num_inputs):
            self.nodes[self._next_node_id] = NodeGene(self._next_node_id, "input")
            self._next_node_id += 1
        for o in range(self.num_outputs):
            self.nodes[self._next_node_id] = NodeGene(self._next_node_id, "output",
                                                       activation=self.output_activation)
            self._next_node_id += 1
        # fully connect inputs to outputs
        in_ids = [n for n, g in self.nodes.items() if g.type == "input"]
        out_ids = [n for n, g in self.nodes.items() if g.type == "output"]
        for i in in_ids:
            for o in out_ids:
                w = np.random.randn() * 0.5
                self.connections[(i, o)] = ConnGene(i, o, float(w), True, self._next_innov)
                self._next_innov += 1

    # ---------------- topology mutations ----------------

    def add_node_mutation(self, rng: np.random.Generator):
        """Insert a node by splitting a random enabled connection.

        Standard NEAT operator. The new node's bias is 0; the split connection's
        weight becomes 1.0 on the incoming side and the original weight on the
        outgoing side, so the function is initially identical.
        """
        enabled_conns = [c for c in self.connections.values() if c.enabled]
        if not enabled_conns:
            return None
        c = enabled_conns[rng.integers(len(enabled_conns))]
        c.enabled = False  # disable the original
        new_id = self._next_node_id
        self._next_node_id += 1
        self.nodes[new_id] = NodeGene(new_id, "hidden", bias=0.0, activation="tanh")
        # in -> new (weight 1)
        self.connections[(c.in_node, new_id)] = ConnGene(c.in_node, new_id, 1.0, True, self._next_innov)
        self._next_innov += 1
        # new -> out (original weight)
        self.connections[(new_id, c.out_node)] = ConnGene(new_id, c.out_node, c.weight, True, self._next_innov)
        self._next_innov += 1
        return new_id

    def add_connection_mutation(self, rng: np.random.Generator, max_tries: int = 20):
        """Add a new connection between two previously unconnected nodes."""
        node_ids = list(self.nodes.keys())
        for _ in range(max_tries):
            i = node_ids[rng.integers(len(node_ids))]
            o = node_ids[rng.integers(len(node_ids))]
            if i == o:
                continue
            if (i, o) in self.connections:
                continue
            # don't allow outgoing edges from output nodes
            if self.nodes[o].type == "input":
                continue
            if self.nodes[i].type == "output":
                continue
            # avoid creating a cycle (cheap check: only allow i->o if i is "earlier" by topological order)
            if self._creates_cycle(i, o):
                continue
            w = float(rng.normal(0, 0.5))
            self.connections[(i, o)] = ConnGene(i, o, w, True, self._next_innov)
            self._next_innov += 1
            return (i, o)
        return None

    def _creates_cycle(self, i: int, o: int) -> bool:
        """Would adding edge i->o create a cycle? True iff there's already a path o->i."""
        if i == o:
            return True
        # BFS from o
        visited = set()
        stack = [o]
        # build adjacency once
        adj: dict[int, list[int]] = {}
        for (a, b), c in self.connections.items():
            if c.enabled:
                adj.setdefault(a, []).append(b)
        while stack:
            n = stack.pop()
            if n == i:
                return True
            if n in visited:
                continue
            visited.add(n)
            stack.extend(adj.get(n, []))
        return False

    def prune_node(self, node_id: int):
        """Remove a node and all its connections."""
        if node_id not in self.nodes:
            return
        if self.nodes[node_id].type != "hidden":
            return  # never remove input/output nodes
        # remove all connections touching it
        to_remove = [k for k in self.connections if k[0] == node_id or k[1] == node_id]
        for k in to_remove:
            del self.connections[k]
        del self.nodes[node_id]

    # ---------------- weight mutation ----------------

    def mutate_weights(self, rng: np.random.Generator, rate: float = 0.8, sigma: float = 0.25,
                        reset_rate: float = 0.1):
        """Gaussian perturbation of weights, with occasional full reset."""
        for c in self.connections.values():
            if rng.random() < rate:
                if rng.random() < reset_rate:
                    c.weight = float(rng.normal(0, 1.0))
                else:
                    c.weight += float(rng.normal(0, sigma))
        for n in self.nodes.values():
            if n.type != "input" and rng.random() < rate:
                n.bias += float(rng.normal(0, sigma))

    def mutate_biases(self, rng: np.random.Generator, rate: float = 0.8, sigma: float = 0.25):
        for n in self.nodes.values():
            if n.type != "input" and rng.random() < rate:
                n.bias += float(rng.normal(0, sigma))

    # ---------------- phenotype / forward ----------------

    def _topological_order(self) -> list[int]:
        """Kahn's algorithm."""
        in_degree: dict[int, int] = {n: 0 for n in self.nodes}
        adj: dict[int, list[int]] = {n: [] for n in self.nodes}
        for (a, b), c in self.connections.items():
            if c.enabled:
                adj[a].append(b)
                in_degree[b] += 1
        queue = [n for n, d in in_degree.items() if d == 0]
        order = []
        while queue:
            n = queue.pop(0)
            order.append(n)
            for m in adj[n]:
                in_degree[m] -= 1
                if in_degree[m] == 0:
                    queue.append(m)
        return order

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """Forward pass. obs shape: (num_inputs,)."""
        order = self._topological_order()
        activations: dict[int, np.ndarray] = {}
        # set inputs
        input_ids = [n for n, g in self.nodes.items() if g.type == "input"]
        for i, n_id in enumerate(input_ids):
            activations[n_id] = float(obs[i])
        # build incoming adjacency for efficiency
        incoming: dict[int, list[tuple[int, float]]] = {}
        for (a, b), c in self.connections.items():
            if c.enabled:
                incoming.setdefault(b, []).append((a, c.weight))
        # forward in topo order
        for n_id in order:
            g = self.nodes[n_id]
            if g.type == "input":
                continue
            s = g.bias
            for (a, w) in incoming.get(n_id, []):
                s += w * activations[a]
            act_fn = ACT_FNS.get(g.activation, np.tanh)
            activations[n_id] = float(act_fn(s))
        # collect outputs
        out_ids = [n for n, g in self.nodes.items() if g.type == "output"]
        return np.array([activations[n] for n in out_ids], dtype=np.float32)

    def to_policy(self):
        """Return a policy_fn(obs)->action suitable for EnvWrapper.evaluate."""
        def policy(obs):
            out = self.forward(np.asarray(obs, dtype=np.float32))
            # discrete argmax
            return int(np.argmax(out))
        return policy

    # ---------------- copying / serialization ----------------

    def clone(self) -> "Genome":
        g = Genome.__new__(Genome)
        g.num_inputs = self.num_inputs
        g.num_outputs = self.num_outputs
        g.output_activation = self.output_activation
        g.nodes = {k: NodeGene(**n.__dict__) for k, n in self.nodes.items()}
        g.connections = {k: ConnGene(**c.__dict__) for k, c in self.connections.items()}
        g.fitness = self.fitness
        g.behavior = None if self.behavior is None else self.behavior.copy()
        g._next_node_id = self._next_node_id
        g._next_innov = self._next_innov
        return g

    @property
    def num_hidden(self) -> int:
        return sum(1 for g in self.nodes.values() if g.type == "hidden")

    @property
    def num_enabled_conns(self) -> int:
        return sum(1 for c in self.connections.values() if c.enabled)

    def summary(self) -> dict:
        return {
            "nodes": len(self.nodes),
            "hidden": self.num_hidden,
            "conns": self.num_enabled_conns,
            "fitness": self.fitness,
        }
