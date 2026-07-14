"""Quick sanity tests for the genome and env wrapper."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.networks.genome import Genome
from src.envs.wrapper import EnvWrapper


def test_genome_forward():
    g = Genome(num_inputs=4, num_outputs=2)
    rng = np.random.default_rng(0)
    obs = rng.standard_normal(4).astype(np.float32)
    out = g.forward(obs)
    assert out.shape == (2,), out.shape
    print(f"[ok] forward pass: out={out}, shape={out.shape}")
    print(f"     initial topology: {len(g.nodes)} nodes, {g.num_enabled_conns} conns")
    # mutate and check topology changes
    for _ in range(5):
        g.add_node_mutation(rng)
    for _ in range(5):
        g.add_connection_mutation(rng)
    out2 = g.forward(obs)
    assert out2.shape == (2,)
    print(f"     after 5 add-node + 5 add-conn: {len(g.nodes)} nodes, {g.num_enabled_conns} conns")
    # test clone
    g2 = g.clone()
    out3 = g2.forward(obs)
    assert np.allclose(out2, out3), "clone mismatch"
    print(f"[ok] clone produces identical forward pass")


def test_env_eval():
    env = EnvWrapper("CartPole-v1", max_steps=500)
    print(f"[info] env: obs_dim={env.obs_dim}, act_dim={env.act_dim}, act_type={env.act_type}")

    def random_policy(obs):
        return int(np.random.randint(2))

    res = env.evaluate(random_policy, num_episodes=1, seed=42, record_trajectory=True)
    print(f"[ok] random policy: fitness={res.fitness:.1f}, steps={res.steps}, behavior_shape={res.behavior.shape}")

    # test a genome policy
    g = Genome(num_inputs=4, num_outputs=2)
    res2 = env.evaluate(g.to_policy(), num_episodes=1, seed=42, record_trajectory=True)
    print(f"[ok] genome policy: fitness={res2.fitness:.1f}, steps={res2.steps}")


def test_speed():
    """Make sure a single CartPole eval is fast enough for population-scale experiments."""
    import time
    env = EnvWrapper("CartPole-v1", max_steps=500)
    g = Genome(num_inputs=4, num_outputs=2)
    rng = np.random.default_rng(0)
    for _ in range(3):
        g.add_node_mutation(rng)
    policy = g.to_policy()
    t0 = time.time()
    N = 50
    for _ in range(N):
        env.evaluate(policy, num_episodes=1, seed=0)
    dt = time.time() - t0
    print(f"[perf] {N} evals in {dt:.3f}s = {1000*dt/N:.2f}ms/eval")


if __name__ == "__main__":
    test_genome_forward()
    test_env_eval()
    test_speed()
