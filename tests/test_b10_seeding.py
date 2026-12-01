"""B10: a training rollout is reproducible from its seed.

Mirrors what every experiments/pde/train_*.py does: seed numpy and torch,
build the agent, build the training environment with seed=args.seed, then
collect a rollout with unseeded resets in between episodes. Needs SUMO.
"""

import hashlib
import os
import shutil

import numpy as np
import pytest

needs_sumo = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)

N_STEPS = 600  # several episodes with a mostly-GO random policy


def _rollout_digest(seed: int, scenario: str = "2", maneuver: str = "stem_left") -> tuple[str, list]:
    import torch
    from env.sumo_env import SumoEnv
    from experiments.pde.collect_rollouts import collect_rollouts
    from models.pde.hjb_aux_agent import HJBAuxAgent

    np.random.seed(seed)
    torch.manual_seed(seed)
    env = SumoEnv(scenario_name=scenario, ego_maneuver=maneuver, seed=seed)
    sumo_seeds = []
    orig_reset = env.reset

    def recording_reset(*a, **k):
        out = orig_reset(*a, **k)
        sumo_seeds.append(out[1]["sumo_seed"])
        return out

    env.reset = recording_reset
    try:
        agent = HJBAuxAgent(obs_dim=int(env.observation_space.shape[0]))
        obs, actions, _, _, _, _, _ = collect_rollouts(env, agent, N_STEPS, 0.99, 0.95)
    finally:
        env.close()
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(obs).tobytes())
    h.update(np.ascontiguousarray(actions).tobytes())
    return h.hexdigest(), sumo_seeds


@needs_sumo
def test_same_seed_same_rollout_different_seed_differs():
    d1, s1 = _rollout_digest(42)
    d2, s2 = _rollout_digest(42)
    d3, s3 = _rollout_digest(43)
    assert len(s1) >= 2, "rollout should span several episodes"
    assert s1 == s2 and d1 == d2
    assert s1 != s3 and d1 != d3
    assert len(set(s1)) == len(s1), "SUMO should get a different seed in every episode"


@needs_sumo
def test_seeded_reset_fixes_sumo_seed():
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1a", ego_maneuver="stem_right")
    try:
        _, i1 = env.reset(seed=123)
        _, i2 = env.reset(seed=123)
        _, i3 = env.reset()
    finally:
        env.close()
    assert i1["sumo_seed"] == i2["sumo_seed"]
    assert i3["sumo_seed"] != i2["sumo_seed"]
