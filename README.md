# ANCA — Adaptive Neuroevolution via Causal Attribution

A modern, fundamental successor to NEAT (NeuroEvolution of Augmenting Topologies) for reinforcement learning. **Not** a hybrid algorithm — every component of classic NEAT is replaced.

## The thesis

NEAT (Stanley & Miikkulainen, 2002) is 20+ years old. Its weaknesses:

1. **Random topology mutations** — adding a node/connection is uniformly random; no signal tells the algorithm *where* the network is information-bottlenecked.
2. **Speciation is a hack** — the compatibility metric (excess/disjoint genes, weight diff) is a heuristic proxy for "is this innovation worth protecting." Expensive and brittle.
3. **Complexification is monotone** — NEAT never prunes topology in a principled way; it only grows.
4. **Within-episode signal is discarded** — every network is a black box during evaluation.
5. **Weight optimization is naive** — Gaussian perturbation. Modern ES (CMA-ES, sep-CMA-ES) have shown that *adaptive* step-size + covariance estimation massively outperforms naive Gaussian mutation.

## ANCA's core shift

Topology changes are **driven by causal attribution signals collected during evaluation**, not by random mutation + speciation protection.

1. **Per-node causal contribution** — measured cheaply during each episode rollout via activation variance × outgoing weight magnitude (an ablation-inspired proxy).
2. **Information-bottleneck-guided growth** — when adding a node, split the connection whose upstream node has high activation entropy but low downstream effect on output.
3. **Causal pruning** — nodes whose contribution falls below a threshold across multiple evaluations are pruned. Non-monotone complexification.
4. **Behavioral diversity preservation (replaces speciation)** — NSGA-II-style multi-objective selection on (fitness, behavioral novelty, parsimony).
5. **Adaptive step-size weight mutation** — sep-CMA-ES-like diagonal covariance adaptation per generation.

## Baselines (SOTA comparison)

| Algorithm | Type | Notes |
|-----------|------|-------|
| Random search | floor | Pure random sampling |
| Classic NEAT (neat-python) | the algorithm we modernize | canonical NEAT implementation |
| sep-CMA-ES (fixed-topology MLP) | modern ES SOTA | gradient-free gold standard |
| PPO (stable-baselines3) | deep RL SOTA | the modern gold standard |

## Repo layout

```
src/
  algorithms/
    base.py              # BaseAlgorithm interface
    random_search.py     # floor baseline
    cmaes_baseline.py    # sep-CMA-ES baseline
    neat_baseline.py     # classic NEAT baseline
    anca.py              # our algorithm (Phase 1)
  envs/wrapper.py        # standardized env + behavior fingerprint
  networks/genome.py     # shared genome / phenotype
  utils/logger.py        # JSON+CSV result logging
experiments/
  run_experiment.py      # CLI entry point
scripts/
  sanity_test.py         # smoke tests
  analyze.py             # plot results (Phase 3)
results/
  raw/                   # JSON + CSV per run
  plots/                 # generated figures
```

## Quick start

```bash
pip install -r requirements.txt
python experiments/run_experiment.py --algo random_search --seed 0 --max-gen 30
python experiments/run_experiment.py --algo cma_es --seed 0 --max-gen 50 --pop-size 32
python experiments/run_experiment.py --algo classic_neat --seed 0 --max-gen 50 --pop-size 128
```
