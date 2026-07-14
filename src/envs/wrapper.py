"""Environment wrappers for standardized evaluation.

All algorithms go through this same interface so comparisons are apples-to-apples.
We track:
  - cumulative reward (the standard fitness)
  - episode length (early-termination signal)
  - behavior trace (binned trajectory statistics for behavioral diversity)

The behavior trace is a compact hashable fingerprint of *how* the agent acted,
not just *how well* it did. This is what our algorithm will use for behavioral
diversity preservation (replacing NEAT's speciation).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EpisodeResult:
    fitness: float                 # cumulative reward
    steps: int                     # episode length
    behavior: np.ndarray           # behavior descriptor (for diversity)
    obs_stats: dict                # observation statistics (for attribution)


def _behavior_descriptor(observations: list[np.ndarray], actions: list[int]) -> np.ndarray:
    """Compact behavior fingerprint.

    We summarize the trajectory with a fixed-length vector of:
      - obs mean (4 for cartpole)        -> tells us "where in state space"
      - obs std  (4)                     -> tells us "how much we explored"
      - action distribution (2 for cartpole) -> tells us "what we did"
      - action switches (1)              -> tells us "how erratic"
    Total: 11 dims for CartPole. Stable across episode lengths.
    """
    if len(observations) == 0:
        return np.zeros(11, dtype=np.float32)
    obs = np.asarray(observations, dtype=np.float32)
    acts = np.asarray(actions, dtype=np.int32)
    obs_mean = obs.mean(axis=0)
    obs_std = obs.std(axis=0)
    # action distribution
    n_acts = 2  # cartpole-specific; we'll generalize later
    act_dist = np.zeros(n_acts, dtype=np.float32)
    for a in acts:
        act_dist[a] += 1
    if acts.size > 0:
        act_dist /= acts.size
    # action switches (fraction of timesteps where action changed)
    if acts.size > 1:
        switches = int(np.sum(acts[1:] != acts[:-1]))
        switch_rate = switches / (acts.size - 1)
    else:
        switch_rate = 0.0
    return np.concatenate([obs_mean, obs_std, act_dist, [switch_rate]]).astype(np.float32)


class EnvWrapper:
    """Wrap a Gymnasium env to standardize evaluation across algorithms.

    Determinism: we expose a `seed` per evaluation so that all individuals in a
    generation are evaluated on the same set of episodes. This is critical for
    fair comparison -- otherwise fitness noise dominates the signal.
    """

    def __init__(self, env_name: str = "CartPole-v1", max_steps: int = 500):
        self.env_name = env_name
        self.max_steps = max_steps
        # build a probe env to read observation/action shapes
        probe = gym.make(env_name)
        self.obs_dim = int(np.prod(probe.observation_space.shape))
        self.act_dim = probe.action_space.n if hasattr(probe.action_space, "n") else probe.action_space.shape[0]
        self.act_type = "discrete" if hasattr(probe.action_space, "n") else "continuous"
        probe.close()

    def evaluate(self, policy_fn, num_episodes: int = 1, seed: int = 0,
                 record_trajectory: bool = False) -> EpisodeResult:
        """Evaluate a policy function on `num_episodes` episodes.

        policy_fn(obs: np.ndarray) -> int or np.ndarray  (the action)

        Returns the *averaged* EpisodeResult across episodes.
        """
        all_rewards = []
        all_steps = []
        all_obs = []
        all_acts = []
        for ep in range(num_episodes):
            env = gym.make(self.env_name)
            obs, _ = env.reset(seed=seed + ep)
            ep_reward = 0.0
            ep_steps = 0
            ep_obs = []
            ep_acts = []
            terminated = truncated = False
            while not (terminated or truncated):
                action = policy_fn(obs)
                if self.act_type == "discrete":
                    action = int(action)
                else:
                    action = np.asarray(action, dtype=np.float32)
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += float(reward)
                ep_steps += 1
                if ep_steps >= self.max_steps:
                    break
                if record_trajectory:
                    ep_obs.append(obs.copy())
                    ep_acts.append(int(action) if self.act_type == "discrete" else None)
            env.close()
            all_rewards.append(ep_reward)
            all_steps.append(ep_steps)
            if record_trajectory:
                all_obs.extend(ep_obs)
                all_acts.extend(ep_acts)

        fitness = float(np.mean(all_rewards))
        steps = int(np.mean(all_steps))
        if record_trajectory and len(all_obs) > 0:
            behavior = _behavior_descriptor(all_obs, [int(a) for a in all_acts if a is not None])
        else:
            # fallback: use simple (fitness, steps) as behavior proxy
            behavior = np.array([fitness, steps], dtype=np.float32)

        # observation statistics placeholder (filled by ANCA's attribution hook)
        obs_stats = {"fitness": fitness, "steps": steps}
        return EpisodeResult(fitness=fitness, steps=steps, behavior=behavior, obs_stats=obs_stats)
