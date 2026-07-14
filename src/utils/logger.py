"""Logger utilities: JSON-serializable results + CSV stats."""
from __future__ import annotations
import json
import os
import csv
from dataclasses import asdict
from typing import Optional
from src.algorithms.base import RunResult


def runresult_to_dict(r: RunResult) -> dict:
    d = {
        "algorithm": r.algorithm,
        "solved": r.solved,
        "solved_gen": r.solved_gen,
        "solved_evals": r.solved_evals,
        "solved_time_s": r.solved_time_s,
        "final_best_fitness": r.final_best_fitness,
        "config": r.config,
        "generations": [asdict(g) for g in r.generations],
    }
    return d


def save_run_result(r: RunResult, out_dir: str = "results/raw"):
    os.makedirs(out_dir, exist_ok=True)
    algo = r.algorithm
    seed = r.config.get("seed", 0)
    path = os.path.join(out_dir, f"{algo}_seed{seed}.json")
    with open(path, "w") as f:
        json.dump(runresult_to_dict(r), f, indent=2)
    print(f"[saved] {path}")
    return path


def save_run_csv(r: RunResult, out_dir: str = "results/raw"):
    os.makedirs(out_dir, exist_ok=True)
    algo = r.algorithm
    seed = r.config.get("seed", 0)
    path = os.path.join(out_dir, f"{algo}_seed{seed}.csv")
    if not r.generations:
        return path
    keys = list(asdict(r.generations[0]).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for g in r.generations:
            row = asdict(g)
            # serialize extra dict as json string
            row["extra"] = json.dumps(row.get("extra", {}))
            writer.writerow(row)
    return path
