"""Random search baseline.

Samples random genomes (random weights, fixed minimal topology) and keeps the
best. This is the *floor* — any reasonable algorithm should beat this.
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
from src.algorithms.base import BaseAlgorithm, RunResult, GenerationStats
from src.networks.genome import Genome
from src.envs.wrapper import EnvWrapper


class RandomSearch(BaseAlgorithm):
    name = "random_search"

    def __init__(self, pop_size: int = 128, episodes_per_eval: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.pop_size = pop_size
        self.episodes_per_eval = episodes_per_eval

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

        for gen in range(self.max_generations):
            gen_t0 = time.time()
            fitnesses = []
            for i in range(self.pop_size):
                g = Genome(num_inputs=env.obs_dim, num_outputs=env.act_dim)
                # randomize all weights
                for c in g.connections.values():
                    c.weight = float(rng.normal(0, 1.0))
                for n in g.nodes.values():
                    if n.type != "input":
                        n.bias = float(rng.normal(0, 1.0))
                res = env.evaluate(g.to_policy(), num_episodes=self.episodes_per_eval,
                                    seed=self.seed + gen, record_trajectory=False)
                g.fitness = res.fitness
                fitnesses.append(res.fitness)
                evals += self.episodes_per_eval

            best = float(np.max(fitnesses))
            mean = float(np.mean(fitnesses))
            median = float(np.median(fitnesses))
            std = float(np.std(fitnesses))
            recent_best.append(best)
            dt = time.time() - gen_t0

            stats = GenerationStats(
                generation=gen, best_fitness=best, mean_fitness=mean,
                median_fitness=median, std_fitness=std, num_evals=evals,
                wall_time_s=time.time() - t0,
                extra={"pop_size": self.pop_size}
            )
            stats_list.append(stats)
            if gen % self.log_every == 0:
                print(f"  [{self.name}] gen {gen:3d} | best {best:6.1f} mean {mean:6.1f} "
                      f"std {std:5.2f} | evals {evals:6d} | {dt:.2f}s")

            solved, idx = self._check_solved(recent_best)
            if solved and solved_gen is None:
                solved_gen = gen
                solved_evals = evals
                solved_time = time.time() - t0
                print(f"  [{self.name}] *** SOLVED at gen {gen} (rolling mean {np.mean(recent_best[-self.solve_window:]):.1f}) ***")
                break

        return RunResult(
            algorithm=self.name,
            solved=solved_gen is not None,
            solved_gen=solved_gen,
            solved_evals=solved_evals,
            solved_time_s=solved_time,
            final_best_fitness=stats_list[-1].best_fitness if stats_list else 0.0,
            generations=stats_list,
            config={"pop_size": self.pop_size, "episodes_per_eval": self.episodes_per_eval,
                     "max_generations": self.max_generations, "seed": self.seed},
        )
