"""ANCA — Adaptive Neuroevolution via Causal Attribution (v1).

The fundamental shift from NEAT: topology changes are *driven by causal
attribution signals collected during evaluation*, not by random mutation +
speciation protection.

v1 components:
  (1) Causal attribution: track per-node activation variance × outgoing weight
      magnitude as a cheap proxy for "how much does this node matter."
  (2) Bottleneck-guided node addition: when adding a node, split the connection
      whose upstream node has high activation entropy but low downstream effect.
  (3) Behavioral diversity preservation: NSGA-II-style multi-objective selection
      on (fitness, novelty, parsimony). No speciation, no compatibility metric.

Pending (v2+):
  - Causal pruning of low-contribution nodes
  - sep-CMA-ES-style adaptive step-size for weight mutation
  - Synergy-driven connection addition
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from dataclasses import dataclass
from typing import Optional
from src.algorithms.base import BaseAlgorithm, RunResult, GenerationStats
from src.networks.genome import Genome, NodeGene, ConnGene, ACT_FNS
from src.envs.wrapper import EnvWrapper


@dataclass
class Individual:
    genome: Genome
    fitness: float = 0.0
    behavior: Optional[np.ndarray] = None
    novelty: float = 0.0
    parsimony: float = 0.0
    attribution: Optional[dict] = None   # node_id -> contribution score


class ANCA(BaseAlgorithm):
    """v1: causal attribution + bottleneck-guided growth + behavioral NSGA-II."""

    name = "anca_v1"

    def __init__(self,
                 pop_size: int = 128,
                 episodes_per_eval: int = 1,
                 # mutation rates
                 node_add_rate: float = 0.3,
                 conn_add_rate: float = 0.5,
                 weight_mutate_rate: float = 0.8,
                 weight_mutate_sigma: float = 0.25,
                 weight_reset_rate: float = 0.1,
                 # selection
                 tournament_k: int = 3,
                 novelty_k: int = 5,
                 # attribution
                 bottleneck_temperature: float = 1.0,
                 **kwargs):
        super().__init__(**kwargs)
        self.pop_size = pop_size
        self.episodes_per_eval = episodes_per_eval
        self.node_add_rate = node_add_rate
        self.conn_add_rate = conn_add_rate
        self.weight_mutate_rate = weight_mutate_rate
        self.weight_mutate_sigma = weight_mutate_sigma
        self.weight_reset_rate = weight_reset_rate
        self.tournament_k = tournament_k
        self.novelty_k = novelty_k
        self.bottleneck_temperature = bottleneck_temperature

    # ---------------- attribution ----------------

    def _evaluate_with_attribution(self, genome: Genome, env: EnvWrapper,
                                    seed: int) -> tuple[float, np.ndarray, dict]:
        """Run one episode, tracking per-node activation stats.

        Returns (fitness, behavior, attribution_dict).
        attribution_dict[node_id] = {
            'act_mean': float,
            'act_var': float,
            'out_weight_mag': float,    # sum of |outgoing enabled weights|
            'contribution': float,       # act_var * out_weight_mag
        }
        """
        import gymnasium as gym
        # accumulators
        act_sum: dict[int, float] = {n: 0.0 for n in genome.nodes}
        act_sqsum: dict[int, float] = {n: 0.0 for n in genome.nodes}
        act_count: dict[int, int] = {n: 0 for n in genome.nodes}
        all_obs = []
        all_acts = []
        total_reward = 0.0
        steps = 0

        # precompute topological order + incoming adjacency (rebuild each call
        # because topology is fixed within an episode but varies across genomes)
        order = genome._topological_order()
        incoming: dict[int, list[tuple[int, float]]] = {}
        for (a, b), c in genome.connections.items():
            if c.enabled:
                incoming.setdefault(b, []).append((a, c.weight))

        # gym env
        g = gym.make(env.env_name)
        obs, _ = g.reset(seed=seed)
        terminated = truncated = False
        while not (terminated or truncated) and steps < env.max_steps:
            # forward pass with attribution tracking
            activations: dict[int, float] = {}
            input_ids = [n for n, gene in genome.nodes.items() if gene.type == "input"]
            for i, n_id in enumerate(input_ids):
                activations[n_id] = float(obs[i])
            for n_id in order:
                gene = genome.nodes[n_id]
                if gene.type == "input":
                    continue
                s = gene.bias
                for (a, w) in incoming.get(n_id, []):
                    s += w * activations[a]
                act_fn = ACT_FNS.get(gene.activation, np.tanh)
                v = float(act_fn(s))
                activations[n_id] = v
                # accumulate stats
                act_sum[n_id] += v
                act_sqsum[n_id] += v * v
                act_count[n_id] += 1

            out_ids = [n for n, gene in genome.nodes.items() if gene.type == "output"]
            out_vec = np.array([activations[n] for n in out_ids], dtype=np.float32)
            action = int(np.argmax(out_vec))

            obs, reward, terminated, truncated, _ = g.step(action)
            total_reward += float(reward)
            steps += 1
            all_obs.append(obs.copy())
            all_acts.append(action)
        g.close()

        # compute per-node attribution
        attribution = {}
        for n_id, gene in genome.nodes.items():
            if act_count[n_id] == 0:
                # node never activated (shouldn't happen for connected nodes)
                attribution[n_id] = {"act_mean": 0.0, "act_var": 0.0,
                                      "out_weight_mag": 0.0, "contribution": 0.0}
                continue
            mean = act_sum[n_id] / act_count[n_id]
            var = act_sqsum[n_id] / act_count[n_id] - mean * mean
            var = max(0.0, var)
            # outgoing weight magnitude
            owm = sum(abs(c.weight) for (a, b), c in genome.connections.items()
                       if c.enabled and a == n_id)
            contribution = var * owm
            attribution[n_id] = {
                "act_mean": mean,
                "act_var": var,
                "out_weight_mag": owm,
                "contribution": contribution,
            }

        # behavior descriptor
        from src.envs.wrapper import _behavior_descriptor
        if len(all_obs) > 0:
            behavior = _behavior_descriptor(all_obs, all_acts)
        else:
            behavior = np.zeros(11, dtype=np.float32)

        return total_reward, behavior, attribution

    # ---------------- bottleneck-guided mutation ----------------

    def _bottleneck_score(self, conn: ConnGene, attribution: dict) -> float:
        """Score how much this connection is an information bottleneck.

        High score = upstream node has high activation variance (lots of
        information) but the connection weight is small (info not getting through).
        """
        upstream = attribution.get(conn.in_node, {})
        upstream_var = upstream.get("act_var", 0.0)
        # we want connections where upstream is "talking" (high var) but the
        # weight is small (so info is being suppressed)
        # score = upstream_var * (1 / (|w| + epsilon))
        return upstream_var / (abs(conn.weight) + 0.1)

    def _add_node_directed(self, genome: Genome, attribution: dict,
                            rng: np.random.Generator) -> Optional[int]:
        """Add a node by splitting the highest-bottleneck connection."""
        enabled_conns = [c for c in genome.connections.values() if c.enabled]
        if not enabled_conns:
            return None
        # score all connections
        scores = np.array([self._bottleneck_score(c, attribution) for c in enabled_conns])
        # softmax sample (so we explore, not just greedily split the top one)
        scores = scores / (self.bottleneck_temperature * (scores.max() + 1e-6))
        probs = np.exp(scores - scores.max())
        probs = probs / probs.sum()
        idx = rng.choice(len(enabled_conns), p=probs)
        c = enabled_conns[idx]
        c.enabled = False
        new_id = genome._next_node_id
        genome._next_node_id += 1
        genome.nodes[new_id] = NodeGene(new_id, "hidden", bias=0.0, activation="tanh")
        genome.connections[(c.in_node, new_id)] = ConnGene(c.in_node, new_id, 1.0, True, genome._next_innov)
        genome._next_innov += 1
        genome.connections[(new_id, c.out_node)] = ConnGene(new_id, c.out_node, c.weight, True, genome._next_innov)
        genome._next_innov += 1
        return new_id

    # ---------------- behavioral novelty ----------------

    def _compute_novelty(self, population: list[Individual]):
        """Compute novelty score for each individual = avg distance to k nearest
        neighbors in behavior space."""
        if len(population) == 0:
            return
        behaviors = np.array([ind.behavior for ind in population], dtype=np.float32)
        # normalize each dimension (so no single dim dominates)
        std = behaviors.std(axis=0) + 1e-6
        behaviors_norm = behaviors / std
        # pairwise distances
        diff = behaviors_norm[:, None, :] - behaviors_norm[None, :, :]
        dists = np.sqrt((diff ** 2).sum(axis=-1))
        k = min(self.novelty_k, len(population) - 1)
        if k < 1:
            for ind in population:
                ind.novelty = 0.0
            return
        # for each individual, take the k smallest nonzero distances
        for i, ind in enumerate(population):
            d = dists[i]
            d = d[d > 0]
            if len(d) == 0:
                ind.novelty = 0.0
            else:
                ind.novelty = float(np.mean(np.sort(d)[:k]))

    # ---------------- NSGA-II selection ----------------

    def _nsga2_select(self, population: list[Individual], n: int) -> list[Individual]:
        """Select n individuals via non-dominated sorting on
        (maximize fitness, maximize novelty, maximize parsimony).

        Parsimony = -num_hidden_nodes (smaller is better).
        """
        for ind in population:
            ind.parsimony = -float(ind.genome.num_hidden)

        objectives = np.array([
            [ind.fitness, ind.novelty, ind.parsimony] for ind in population
        ], dtype=np.float32)
        # non-dominated sort -> list of fronts (each is a list of int indices)
        fronts = self._non_dominated_sort(objectives)
        selected: list[Individual] = []
        for front in fronts:
            if len(selected) + len(front) <= n:
                selected.extend(population[i] for i in front)
            else:
                # fill remaining slots with crowding-distance-sorted members
                front_inds = [population[i] for i in front]
                front_inds.sort(key=lambda ind: -self._crowding_distance(ind, front_inds))
                selected.extend(front_inds[:n - len(selected)])
                break
            if len(selected) >= n:
                break
        return selected[:n]

    def _non_dominated_sort(self, objectives: np.ndarray) -> list[list[int]]:
        """Returns list of fronts; each front is a list of int indices."""
        n = len(objectives)
        dominated_by: list[set[int]] = [set() for _ in range(n)]
        domination_count = np.zeros(n, dtype=int)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                # i dominates j if i >= j in all objectives and > in at least one
                if np.all(objectives[i] >= objectives[j]) and np.any(objectives[i] > objectives[j]):
                    dominated_by[i].add(j)
                    domination_count[j] += 1
        fronts: list[list[int]] = []
        current_front = [i for i in range(n) if domination_count[i] == 0]
        while current_front:
            fronts.append(current_front)
            next_front = []
            for i in current_front:
                for j in dominated_by[i]:
                    domination_count[j] -= 1
                    if domination_count[j] == 0:
                        next_front.append(j)
            current_front = next_front
        return fronts

    def _crowding_distance(self, ind: Individual, front: list[Individual]) -> float:
        """Crowding distance: how isolated is this individual in objective space?"""
        if len(front) <= 2:
            return float("inf")
        # get objective vectors
        objs = np.array([[i.fitness, i.novelty, i.parsimony] for i in front], dtype=np.float32)
        # find ind's position
        try:
            idx = front.index(ind)
        except ValueError:
            return 0.0
        cd = 0.0
        for d in range(3):
            col = objs[:, d]
            order = np.argsort(col)
            # find rank of idx in this dim
            rank = int(np.where(order == idx)[0][0])
            if rank == 0 or rank == len(front) - 1:
                cd += float(col.max() - col.min())  # extreme -> infinite crowding
            else:
                cd += float(col[order[rank + 1]] - col[order[rank - 1]])
        return cd

    # ---------------- main loop ----------------

    def train(self) -> RunResult:
        rng = np.random.default_rng(self.seed)
        env = EnvWrapper(self.env_name)
        stats_list = []
        recent_best = []
        evals = 0
        t0 = time.time()
        solved_gen = None
        solved_evals = None
        solved_time = None

        # init population
        population: list[Individual] = []
        for _ in range(self.pop_size):
            g = Genome(num_inputs=env.obs_dim, num_outputs=env.act_dim)
            # randomize initial weights
            for c in g.connections.values():
                c.weight = float(rng.normal(0, 1.0))
            for n in g.nodes.values():
                if n.type != "input":
                    n.bias = float(rng.normal(0, 0.5))
            population.append(Individual(genome=g))

        for gen in range(self.max_generations):
            gen_t0 = time.time()
            # evaluate with attribution
            for ind in population:
                fit, beh, attr = self._evaluate_with_attribution(
                    ind.genome, env, seed=self.seed + gen)
                ind.fitness = fit
                ind.behavior = beh
                ind.attribution = attr
                evals += self.episodes_per_eval

            # compute novelty
            self._compute_novelty(population)

            # stats
            fits = [ind.fitness for ind in population]
            best = float(np.max(fits))
            mean = float(np.mean(fits))
            median = float(np.median(fits))
            std = float(np.std(fits))
            recent_best.append(best)
            dt = time.time() - gen_t0

            # NSGA-II selection — top half become parents
            parents = self._nsga2_select(population, max(2, self.pop_size // 2))
            # if selection produced fewer than expected (edge case), fall back to top-fitness
            if len(parents) < 2:
                parents = sorted(population, key=lambda x: -x.fitness)[:max(2, self.pop_size // 2)]

            # produce next generation
            next_pop: list[Individual] = []
            # elitism: keep top-2 by fitness
            top2 = sorted(population, key=lambda x: -x.fitness)[:2]
            next_pop.extend([Individual(genome=p.genome.clone()) for p in top2])

            while len(next_pop) < self.pop_size:
                # tournament selection of parent
                p_idx = rng.integers(len(parents))
                parent = parents[p_idx]
                child = parent.genome.clone()
                # directed node addition (if attribution is informative)
                if rng.random() < self.node_add_rate and parent.attribution is not None:
                    self._add_node_directed(child, parent.attribution, rng)
                # random connection addition (still some exploration)
                if rng.random() < self.conn_add_rate:
                    child.add_connection_mutation(rng)
                # weight mutation
                child.mutate_weights(rng, rate=self.weight_mutate_rate,
                                      sigma=self.weight_mutate_sigma,
                                      reset_rate=self.weight_reset_rate)
                next_pop.append(Individual(genome=child))

            stats = GenerationStats(
                generation=gen, best_fitness=best, mean_fitness=mean,
                median_fitness=median, std_fitness=std, num_evals=evals,
                wall_time_s=time.time() - t0,
                extra={
                    "pop_size": self.pop_size,
                    "avg_hidden": float(np.mean([ind.genome.num_hidden for ind in population])),
                    "max_hidden": int(np.max([ind.genome.num_hidden for ind in population])),
                    "avg_novelty": float(np.mean([ind.novelty for ind in population])),
                }
            )
            stats_list.append(stats)
            if gen % self.log_every == 0:
                print(f"  [{self.name}] gen {gen:3d} | best {best:6.1f} mean {mean:6.1f} "
                      f"std {std:5.2f} | hid:avg {stats.extra['avg_hidden']:.1f} "
                      f"max {stats.extra['max_hidden']} | evals {evals:6d} | {dt:.2f}s")

            solved, idx = self._check_solved(recent_best)
            if solved and solved_gen is None:
                solved_gen = gen
                solved_evals = evals
                solved_time = time.time() - t0
                print(f"  [{self.name}] *** SOLVED at gen {gen} ***")
                break

            population = next_pop

        return RunResult(
            algorithm=self.name,
            solved=solved_gen is not None,
            solved_gen=solved_gen,
            solved_evals=solved_evals,
            solved_time_s=solved_time,
            final_best_fitness=stats_list[-1].best_fitness if stats_list else 0.0,
            generations=stats_list,
            config={"pop_size": self.pop_size, "episodes_per_eval": self.episodes_per_eval,
                     "node_add_rate": self.node_add_rate, "conn_add_rate": self.conn_add_rate,
                     "max_generations": self.max_generations, "seed": self.seed},
        )
