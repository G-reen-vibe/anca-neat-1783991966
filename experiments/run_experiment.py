"""Experiment runner.

Usage:
    python experiments/run_experiment.py --algo random_search --seed 0
    python experiments/run_experiment.py --algo cma_es --seed 0
    python experiments/run_experiment.py --algo classic_neat --seed 0
    python experiments/run_experiment.py --algo anca --seed 0
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
import numpy as np
from src.algorithms.random_search import RandomSearch
from src.algorithms.cmaes_baseline import CMAESBaseline
from src.algorithms.neat_baseline import NeatBaseline
from src.utils.logger import save_run_result, save_run_csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", required=True,
                    choices=["random_search", "cma_es", "classic_neat", "anca"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env", default="CartPole-v1")
    p.add_argument("--max-gen", type=int, default=100)
    p.add_argument("--pop-size", type=int, default=128)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--out-dir", default="results/raw")
    p.add_argument("--solve-threshold", type=float, default=475.0)
    args = p.parse_args()

    print(f"\n=== Running {args.algo} on {args.env} (seed={args.seed}) ===")
    t0 = time.time()

    common = dict(
        env_name=args.env,
        max_generations=args.max_gen,
        solve_threshold=args.solve_threshold,
        seed=args.seed,
        log_every=1,
    )

    if args.algo == "random_search":
        alg = RandomSearch(pop_size=args.pop_size, episodes_per_eval=args.episodes, **common)
    elif args.algo == "cma_es":
        alg = CMAESBaseline(pop_size=args.pop_size, episodes_per_eval=args.episodes, **common)
    elif args.algo == "classic_neat":
        alg = NeatBaseline(pop_size=args.pop_size, episodes_per_eval=args.episodes, **common)
    elif args.algo == "anca":
        # placeholder until ANCA is implemented; will be replaced
        from src.algorithms.anca import ANCA
        alg = ANCA(pop_size=args.pop_size, episodes_per_eval=args.episodes, **common)
    else:
        raise ValueError(args.algo)

    result = alg.train()
    dt = time.time() - t0
    print(f"\n=== {args.algo} finished in {dt:.1f}s ===")
    print(f"    solved={result.solved} gen={result.solved_gen} evals={result.solved_evals} time={result.solved_time_s}")
    save_run_result(result, out_dir=args.out_dir)
    save_run_csv(result, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
