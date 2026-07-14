"""Base class for all algorithms. Standardizes the experiment loop."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional
import time
import numpy as np


@dataclass
class GenerationStats:
    generation: int
    best_fitness: float
    mean_fitness: float
    median_fitness: float
    std_fitness: float
    num_evals: int
    wall_time_s: float
    extra: dict = field(default_factory=dict)


@dataclass
class RunResult:
    algorithm: str
    solved: bool                # reached solve threshold?
    solved_gen: Optional[int]   # generation at which solved
    solved_evals: Optional[int] # total env evals at solve
    solved_time_s: Optional[float]
    final_best_fitness: float
    generations: list  # list of GenerationStats
    config: dict


class BaseAlgorithm(ABC):
    """Common interface every algorithm implements.

    Subclasses must implement:
      - train() -> RunResult
    """

    name: str = "base"

    def __init__(self, env_name: str = "CartPole-v1",
                 max_generations: int = 100,
                 solve_threshold: float = 475.0,
                 solve_window: int = 10,
                 seed: int = 0,
                 log_every: int = 1):
        self.env_name = env_name
        self.max_generations = max_generations
        self.solve_threshold = solve_threshold
        self.solve_window = solve_window    # rolling window for solve detection
        self.seed = seed
        self.log_every = log_every
        self._total_evals = 0
        self._start_time = 0.0

    @abstractmethod
    def train(self) -> RunResult:
        ...

    def _check_solved(self, recent_best: list[float]) -> tuple[bool, Optional[int]]:
        """Return (solved, gen_index) where gen_index is when the rolling
        mean first exceeded the threshold."""
        if len(recent_best) < self.solve_window:
            return False, None
        rolling = float(np.mean(recent_best[-self.solve_window:]))
        if rolling >= self.solve_threshold:
            return True, len(recent_best) - self.solve_window
        return False, None
