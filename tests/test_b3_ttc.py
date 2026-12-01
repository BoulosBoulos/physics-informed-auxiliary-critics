"""B3: TTC is the time to reach the 2 m safety radius (one helper, numpy and torch)."""

import math
import os
import shutil

import numpy as np
import pytest
import torch

from state.ttc import T_CAP, ttc_np, ttc_torch

# (dx, dy, dvx, dvy, expected)
CASES = [
    (10.0, 0.0, -5.0, 0.0, 1.6),     # head-on at 10 m, closing at 5 m/s: (10 - 2) / 5
    (0.0, 3.5, 0.0, 0.0, T_CAP),     # parallel at equal speed (relative velocity 0)
    (20.0, 5.0, -5.0, 0.0, T_CAP),   # passing with a 5 m miss
    (1.0, 1.0, 3.0, -2.0, 0.0),      # already within 2 m
    (10.0, 0.0, 5.0, 0.0, T_CAP),    # moving apart
    (0.0, 2.0, 0.0, -1.0, 0.0),      # exactly on the radius
    (1000.0, 0.0, -1.0, 0.0, T_CAP), # on a collision course but far away: capped, not 0
]


@pytest.mark.parametrize("dx, dy, dvx, dvy, expected", CASES)
def test_cases_numpy(dx, dy, dvx, dvy, expected):
    assert math.isclose(ttc_np(dx, dy, dvx, dvy), expected, abs_tol=1e-6)


def test_torch_matches_numpy():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.uniform(-30, 30, (2000, 4)), np.array([c[:4] for c in CASES])])
    got = ttc_torch(*[torch.tensor(pts[:, k], dtype=torch.float64) for k in range(4)]).numpy()
    want = np.array([ttc_np(*row) for row in pts])
    assert np.allclose(got, want, atol=1e-6)
    assert np.all((want >= 0) & (want <= T_CAP))


def test_grazing_miss_just_inside_radius():
    # closest approach 1.9 m: enters the disc; time = (along-track distance to entry) / speed
    t = ttc_np(10.0, 1.9, -1.0, 0.0)
    assert math.isclose(t, 10.0 - math.sqrt(4.0 - 1.9 ** 2), abs_tol=1e-9)


def test_surrogate_and_collocation_use_the_helper():
    """The surrogate's TTC for a head-on agent equals the helper's value."""
    from models.pde.dynamics import BehavioralDynamics
    from models.pde.state_builder import XI_DIM

    xi = torch.zeros(1, XI_DIM)
    xi[0, 0] = 0.0                  # ego stopped
    s = 12                          # agent 1
    xi[0, s + 0], xi[0, s + 2] = 12.0, -5.0
    xi[0, s + 5] = 5.0
    xi[0, s + 21] = 1.0             # mask
    nxt = BehavioralDynamics().one_step(xi, 0)  # STOP
    dx_new = 12.0 - 5.0 * 0.1
    assert math.isclose(float(nxt[0, s + 13]), (dx_new - 2.0) / 5.0, abs_tol=1e-5)
    assert math.isclose(float(nxt[0, 7]), (dx_new - 2.0) / 5.0, abs_tol=1e-5)


needs_sumo = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


@needs_sumo
@pytest.mark.parametrize("scenario, maneuver, expect_conflict", [("2", "stem_left", True), ("1c", "left_stem", False)])
def test_environment_ttc_in_range(scenario, maneuver, expect_conflict):
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name=scenario, ego_maneuver=maneuver, seed=11)
    ttcs, mins = [], []
    try:
        obs, info = env.reset()
        for t in range(300):
            obs, _, term, trunc, info = env.step(3 if t % 20 < 12 else 0)
            for k in range(5):
                if obs[24 + 22 * k + 21] > 0.5:
                    ttcs.append(float(obs[24 + 22 * k + 13]))
            mins.append(float(info["ttc_min"]))
            if term or trunc:
                obs, info = env.reset()
    finally:
        env.close()
    assert ttcs and all(0.0 <= x <= T_CAP for x in ttcs)
    assert all(0.0 <= x <= T_CAP for x in mins)
    if expect_conflict:  # 1c: the motorcycle usually passes before this slow test policy arrives
        assert min(mins) < T_CAP, "expected at least one real conflict in 300 steps"
