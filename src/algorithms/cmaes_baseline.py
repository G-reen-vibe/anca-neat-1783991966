"""CMA-ES baseline on a fixed-topology MLP.

CMA-ES (Covariance Matrix Adaptation Evolution Strategy) is the modern gold
standard for gradient-free black-box optimization. It's our strongest
gradient-free SOTA baseline.

We use sep-CMA-ES (diagonal covariance) for speed/memory, since the weight
vector is small (~50-100 dims). For larger problems full CMA-ES would be too
slow, but for CartPole this is fine.

The "fixed topology" MLP is a fully-connected 4 -> 8 -> 2 network with tanh
activations. This is a fair baseline: same phenotype class as our genome, but
the topology is fixed and only weights are evolved.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from src.algorithms.base import BaseAlgorithm, RunResult, GenerationStats
from src.networks.genome import Genome
from src.envs.wrapper import EnvWrapper

# We use cma package; sep-CMA-ES via diagonal option
import cma


class CMAESBaseline(BaseAlgorithm):
    name = "cma_es"

    def __init__(self, hidden_size: int = 8, pop_size: int = 32,
                 sigma0: float = 0.5, episodes_per_eval: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.pop_size = pop_size
        self.sigma0 = sigma0
        self.episodes_per_eval = episodes_per_eval

    def _make_seed_genome(self, env: EnvWrapper) -> Genome:
        """Build a fixed-topology MLP: inputs -> hidden -> outputs."""
        from src.networks.genome import NodeGene, ConnGene
        g = Genome(num_inputs=env.obs_dim, num_outputs=env.act_dim)
        # add hidden layer
        hidden_ids = []
        in_ids = [n for n, gene in g.nodes.items() if gene.type == "input"]
        out_ids = [n for n, gene in g.nodes.items() if gene.type == "output"]
        for _ in range(self.hidden_size):
            new_id = g._next_node_id
            g._next_node_id += 1
            g.nodes[new_id] = NodeGene(id=new_id, type="hidden")
            hidden_ids.append(new_id)
        # remove all input->output connections
        keys_to_remove = list(g.connections.keys())
        for k in keys_to_remove:
            del g.connections[k]
        # fully connect input -> hidden and hidden -> output
        for i in in_ids:
            for h in hidden_ids:
                g.connections[(i, h)] = ConnGene(in_node=i, out_node=h, weight=0.0,
                                                  enabled=True, innovation=g._next_innov)
                g._next_innov += 1
        for h in hidden_ids:
            for o in out_ids:
                g.connections[(h, o)] = ConnGene(in_node=h, out_node=o, weight=0.0,
                                                  enabled=True, innovation=g._next_innov)
                g._next_innov += 1
        return g

    def _genome_to_vec(self, g: Genome) -> np.ndarray:
        """Flatten all weights + biases into a single vector (CMA-ES parameter)."""
        # ordering: conns in sorted order, then biases (sorted by node id, excluding inputs)
        conn_keys = sorted(g.connections.keys())
        w = np.array([g.connections[k].weight for k in conn_keys], dtype=np.float64)
        bias_keys = sorted([n for n, gene in g.nodes.items() if gene.type != "input"])
        b = np.array([g.nodes[n].bias for n in bias_keys], dtype=np.float64)
        return np.concatenate([w, b])

    def _vec_to_genome(self, g: Genome, vec: np.ndarray) -> Genome:
        g2 = g.clone()
        conn_keys = sorted(g2.connections.keys())
        n_w = len(conn_keys)
        for i, k in enumerate(conn_keys):
            g2.connections[k].weight = float(vec[i])
        bias_keys = sorted([n for n, gene in g2.nodes.items() if gene.type != "input"])
        for i, n in enumerate(bias_keys):
            g2.nodes[n].bias = float(vec[n_w + i])
        return g2

    def train(self) -> RunResult:
        env = EnvWrapper(self.env_name)
        seed_genome = self._make_seed_genome(env)
        x0 = self._genome_to_vec(seed_genome)
        n_dim = len(x0)

        # We implement our own generational CMA-ES loop so we can plug in our
        # env evaluation + track per-generation stats. Uses cma.CMAEvolutionStrategy
        # but with ask-and-tell interface so we control the loop.
        es = cma.CMAEvolutionStrategy(x0, self.sigma0, {
            "popsize": self.pop_size,
            "maxiter": self.max_generations,
            "seed": self.seed,
            "verbose": -9,
            "CMA_diagonal": True,    # sep-CMA-ES for speed
            "bounds": [-5, 5],
        })

        stats_list = []
        recent_best = []
        evals = 0
        t0 = time.time()
        solved_gen = None
        solved_evals = None
        solved_time = None
        gen = 0

        while not es.stop():
            if gen >= self.max_generations:
                break
            gen_t0 = time.time()
            solutions = es.ask()
            fitnesses = []
            for vec in solutions:
                g = self._vec_to_genome(seed_genome, np.asarray(vec))
                res = env.evaluate(g.to_policy(), num_episodes=self.episodes_per_eval,
                                    seed=self.seed + gen, record_trajectory=False)
                # CMA-ES minimizes, so negate
                fitnesses.append(-res.fitness)
                evals += self.episodes_per_eval
            es.tell(solutions, fitnesses)

            # for stats, fitness = -min(fitnesses) = max reward
            pos = [-f for f in fitnesses]
            best = float(np.max(pos))
            mean = float(np.mean(pos))
            median = float(np.median(pos))
            std = float(np.std(pos))
            recent_best.append(best)
            dt = time.time() - gen_t0

            stats = GenerationStats(
                generation=gen, best_fitness=best, mean_fitness=mean,
                median_fitness=median, std_fitness=std, num_evals=evals,
                wall_time_s=time.time() - t0,
                extra={"sigma": float(es.sigma), "dim": n_dim}
            )
            stats_list.append(stats)
            if gen % self.log_every == 0:
                print(f"  [{self.name}] gen {gen:3d} | best {best:6.1f} mean {mean:6.1f} "
                      f"std {std:5.2f} sigma {es.sigma:.3f} | evals {evals:6d} | {dt:.2f}s")

            solved, idx = self._check_solved(recent_best)
            if solved and solved_gen is None:
                solved_gen = gen
                solved_evals = evals
                solved_time = time.time() - t0
                print(f"  [{self.name}] *** SOLVED at gen {gen} ***")
                break
            gen += 1

        return RunResult(
            algorithm=self.name,
            solved=solved_gen is not None,
            solved_gen=solved_gen,
            solved_evals=solved_evals,
            solved_time_s=solved_time,
            final_best_fitness=stats_list[-1].best_fitness if stats_list else 0.0,
            generations=stats_list,
            config={"hidden_size": self.hidden_size, "pop_size": self.pop_size,
                     "sigma0": self.sigma0, "episodes_per_eval": self.episodes_per_eval,
                     "max_generations": self.max_generations, "seed": self.seed},
        )
