"""Classic NEAT baseline (via neat-python library).

This is the algorithm we're modernizing. We use the standard neat-python library
with a config tuned for CartPole-v1 (the canonical NEAT benchmark).
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
import neat
from src.algorithms.base import BaseAlgorithm, RunResult, GenerationStats
from src.envs.wrapper import EnvWrapper


# Complete NEAT config for CartPole-v1 (neat-python v2 requires all fields).
NEAT_CONFIG_STR = """
[NEAT]
fitness_criterion     = max
fitness_threshold     = 475.0
pop_size              = 128
reset_on_extinction   = False
no_fitness_termination = True

[DefaultGenome]
num_inputs              = 4
num_hidden              = 0
num_outputs             = 2
initial_connection      = full
feed_forward            = True
compatibility_disjoint_coefficient = 1.0
compatibility_weight_coefficient   = 0.5
conn_add_prob           = 0.5
conn_delete_prob        = 0.2
node_add_prob           = 0.3
node_delete_prob        = 0.1
single_structural_mutation = false
structural_mutation_surer = default

# Node gene attributes
activation_default      = tanh
activation_mutate_rate  = 0.1
activation_options      = tanh relu sigmoid
aggregation_default     = sum
aggregation_mutate_rate = 0.0
aggregation_options     = sum
bias_init_mean          = 0.0
bias_init_stdev         = 1.0
bias_init_type          = gaussian
bias_max_value          = 30.0
bias_min_value          = -30.0
bias_mutate_power       = 0.5
bias_mutate_rate        = 0.7
bias_replace_rate       = 0.1
response_init_mean      = 1.0
response_init_stdev     = 0.0
response_init_type      = gaussian
response_max_value      = 30.0
response_min_value      = -30.0
response_mutate_power   = 0.0
response_mutate_rate    = 0.0
response_replace_rate   = 0.0
time_constant_init_mean = 1.0
time_constant_init_stdev = 0.0
time_constant_init_type = gaussian
time_constant_max_value = 10.0
time_constant_min_value = 0.01
time_constant_mutate_power = 0.0
time_constant_mutate_rate = 0.0
time_constant_replace_rate = 0.0

# Connection gene attributes
weight_init_mean        = 0.0
weight_init_stdev       = 1.0
weight_init_type        = gaussian
weight_max_value        = 30.0
weight_min_value        = -30.0
weight_mutate_power     = 0.5
weight_mutate_rate      = 0.8
weight_replace_rate     = 0.1
enabled_default         = True
enabled_mutate_rate     = 0.01

[DefaultSpeciesSet]
compatibility_threshold = 3.0

[DefaultStagnation]
species_fitness_func = max
max_stagnation       = 15
species_elitism      = 2

[DefaultReproduction]
elitism            = 2
survival_threshold = 0.2
"""


class NeatBaseline(BaseAlgorithm):
    name = "classic_neat"

    def __init__(self, pop_size: int = 128, episodes_per_eval: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.pop_size = pop_size
        self.episodes_per_eval = episodes_per_eval

    def train(self) -> RunResult:
        env = EnvWrapper(self.env_name)

        config_text = NEAT_CONFIG_STR.replace("pop_size              = 128",
                                              f"pop_size              = {self.pop_size}")
        config_text = config_text.replace("num_inputs              = 4",
                                          f"num_inputs              = {env.obs_dim}")
        config_text = config_text.replace("num_outputs             = 2",
                                          f"num_outputs             = {env.act_dim}")
        config_text = config_text.replace("fitness_threshold     = 475.0",
                                          f"fitness_threshold     = {self.solve_threshold + 0.001}")

        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".cfg", delete=False) as f:
            f.write(config_text)
            cfg_path = f.name
        config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                             neat.DefaultSpeciesSet, neat.DefaultStagnation,
                             cfg_path)
        os.unlink(cfg_path)

        pop = neat.Population(config)
        pop.add_reporter(neat.StdOutReporter(False))
        stats_reporter = neat.StatisticsReporter()
        pop.add_reporter(stats_reporter)

        stats_list = []
        recent_best = []
        evals = [0]
        t0 = time.time()
        solved_gen = [None]
        solved_evals = [None]
        solved_time = [None]
        gen_counter = [0]
        stopped_early = [False]

        def eval_genomes(genomes, neat_config):
            if stopped_early[0]:
                raise neat.CompleteExtinctionException("stopped")
            cur_gen = gen_counter[0]
            for genome_id, genome in genomes:
                net = neat.nn.FeedForwardNetwork.create(genome, neat_config)
                def policy(obs, _net=net):
                    o = _net.activate(np.asarray(obs, dtype=np.float32))
                    return int(np.argmax(o))
                res = env.evaluate(policy, num_episodes=self.episodes_per_eval,
                                    seed=self.seed + cur_gen, record_trajectory=False)
                genome.fitness = res.fitness
                evals[0] += self.episodes_per_eval

            fits = [g.fitness for _, g in genomes]
            best = float(np.max(fits))
            mean = float(np.mean(fits))
            median = float(np.median(fits))
            std = float(np.std(fits))
            recent_best.append(best)

            stats = GenerationStats(
                generation=cur_gen, best_fitness=best, mean_fitness=mean,
                median_fitness=median, std_fitness=std, num_evals=evals[0],
                wall_time_s=time.time() - t0,
                extra={"species": len(pop.species.species)}
            )
            stats_list.append(stats)
            if cur_gen % self.log_every == 0:
                print(f"  [{self.name}] gen {cur_gen:3d} | best {best:6.1f} mean {mean:6.1f} "
                      f"std {std:5.2f} species {len(pop.species.species)} | evals {evals[0]:6d}")

            if len(recent_best) >= self.solve_window:
                rolling = float(np.mean(recent_best[-self.solve_window:]))
                if rolling >= self.solve_threshold and solved_gen[0] is None:
                    solved_gen[0] = cur_gen
                    solved_evals[0] = evals[0]
                    solved_time[0] = time.time() - t0
                    print(f"  [{self.name}] *** SOLVED at gen {cur_gen} (rolling {rolling:.1f}) ***")
                    stopped_early[0] = True
                    raise neat.CompleteExtinctionException("solved")

            gen_counter[0] += 1

        try:
            pop.run(eval_genomes, self.max_generations)
        except neat.CompleteExtinctionException:
            pass

        return RunResult(
            algorithm=self.name,
            solved=solved_gen[0] is not None,
            solved_gen=solved_gen[0],
            solved_evals=solved_evals[0],
            solved_time_s=solved_time[0],
            final_best_fitness=stats_list[-1].best_fitness if stats_list else 0.0,
            generations=stats_list,
            config={"pop_size": self.pop_size, "episodes_per_eval": self.episodes_per_eval,
                     "max_generations": self.max_generations, "seed": self.seed},
        )
