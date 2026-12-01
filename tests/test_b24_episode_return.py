"""B24: the logged return is the mean undiscounted return of completed episodes."""

import math

import numpy as np
import pytest

from experiments.pde.collect_rollouts import collect_rollouts
from experiments.pde import run_metadata
from models.drppo import DRPPO


@pytest.fixture(autouse=True)
def _no_xi(monkeypatch):
    """The fake env has no traffic state, so skip building xi."""
    from experiments.pde import collect_rollouts as cr
    monkeypatch.setattr(cr.ReducedPDEState, "build",
                        lambda self, built, info: np.zeros(79, np.float32))


class _FakeEnv:
    """Episode k lasts lengths[k] steps; every step pays reward k+1; the last one succeeds."""

    def __init__(self, lengths):
        self.lengths, self.k, self.t = lengths, 0, 0

    def reset(self, **_):
        self.t = 0
        return np.zeros(135, np.float32), {}

    def step(self, _a):
        self.t += 1
        r = float(self.k + 1)
        end = self.t >= self.lengths[self.k % len(self.lengths)]
        info = {"success": end, "collision": False}
        if end:
            self.k += 1
        return np.zeros(135, np.float32), r, end, False, info


def test_mean_episode_return_counts_completed_episodes_only():
    env = _FakeEnv([3, 4, 100])
    agent = DRPPO(obs_dim=135, n_actions=5)
    # 10 steps: episode 1 = 3 x 1, episode 2 = 4 x 2, then 3 steps of an unfinished episode
    *_, extra, _h = collect_rollouts(env, agent, 10, 0.99, 0.95)
    assert extra["episode_returns"] == [3.0, 8.0]
    assert extra["mean_episode_return"] == 5.5


def test_no_completed_episode_gives_nan():
    env = _FakeEnv([100])
    agent = DRPPO(obs_dim=135, n_actions=5)
    *_, extra, _h = collect_rollouts(env, agent, 5, 0.99, 0.95)
    assert math.isnan(extra["mean_episode_return"])


def test_metrics_csv_uses_new_column():
    cols = run_metadata.METRICS_COLUMNS
    assert "mean_episode_return" in cols and "mean_reward" not in cols
