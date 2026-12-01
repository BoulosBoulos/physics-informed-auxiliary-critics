"""B1: SUMO angles (degrees clockwise from north) converted to math headings.

Unit tests need nothing. The simulator tests need SUMO (eclipse-sumo 1.26.0)
and are skipped if `sumo` cannot be found.
"""

import math
import os
import shutil

import numpy as np
import pytest

from state.builder import sumo_angle_to_psi


@pytest.mark.parametrize(
    "angle_deg, psi_expected",
    [(0.0, math.pi / 2), (90.0, 0.0), (180.0, -math.pi / 2), (270.0, math.pi), (45.0, math.pi / 4), (360.0, math.pi / 2)],
)
def test_conversion(angle_deg, psi_expected):
    psi = sumo_angle_to_psi(angle_deg)
    assert math.isclose(math.cos(psi), math.cos(psi_expected), abs_tol=1e-9)
    assert math.isclose(math.sin(psi), math.sin(psi_expected), abs_tol=1e-9)
    assert -math.pi <= psi <= math.pi


def _sumo_available() -> bool:
    home = os.environ.get("SUMO_HOME")
    return bool(shutil.which("sumo") or (home and os.path.exists(os.path.join(home, "bin", "sumo"))))


needs_sumo = pytest.mark.skipif(not _sumo_available(), reason="SUMO not installed")


def _run(scenario, maneuver, seed, n_steps, action=3):
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name=scenario, ego_maneuver=maneuver)
    rows = []
    try:
        _, info = env.reset(seed=seed)
        rows.append(info["raw_obs"])
        for _ in range(n_steps):
            _, _, term, trunc, info = env.step(action)
            rows.append(info["raw_obs"])
            if term or trunc:
                break
    finally:
        env.close()
    return rows


def _ego_psi_on_approach(rows):
    """Ego heading at steps where it is moving and well before the junction."""
    return [r["ego"]["psi"] for r in rows[1:] if r["ego"]["v"] > 1.0 and r["geom"].get("d_cz", 0.0) > 10.0]


@needs_sumo
def test_ego_heading_on_stem_is_north():
    psis = _ego_psi_on_approach(_run("1a", "stem_right", seed=101, n_steps=40))
    assert psis, "ego never moved on its approach"
    assert all(abs(p - math.pi / 2) < 0.1 for p in psis)


@needs_sumo
def test_ego_heading_on_left_arm_is_east():
    psis = _ego_psi_on_approach(_run("1a", "left_right", seed=101, n_steps=40))
    assert psis, "ego never moved on its approach"
    assert all(abs(p) < 0.1 for p in psis)


@needs_sumo
def test_lane_heading_error_small_on_straight_approach():
    rows = _run("1a", "stem_right", seed=101, n_steps=40)
    e_psi = [r["geom"]["e_psi"] for r in rows[1:] if r["ego"]["v"] > 1.0 and r["geom"].get("d_cz", 0.0) > 10.0]
    assert e_psi and all(abs(e) < 0.1 for e in e_psi)


@needs_sumo
@pytest.mark.parametrize("scenario, maneuver", [("1a", "stem_right"), ("1b", "stem_right"), ("1c", "left_stem")])
def test_heading_matches_displacement(scenario, maneuver):
    """For moving agents (ego included), (cos psi, sin psi) points where the agent goes next."""
    rows = _run(scenario, maneuver, seed=7, n_steps=150, action=1)
    cosines = []
    for prev, curr in zip(rows[:-1], rows[1:]):
        before = {"ego": prev["ego"], **{a["id"]: a for a in prev["agents"]}}
        after = {"ego": curr["ego"], **{a["id"]: a for a in curr["agents"]}}
        for aid, a0 in before.items():
            a1 = after.get(aid)
            if a1 is None:
                continue
            d = np.asarray(a1["p"], float) - np.asarray(a0["p"], float)
            if np.linalg.norm(d) < 0.05 or a0["v"] < 0.5:  # not moving
                continue
            heading = np.array([math.cos(a0["psi"]), math.sin(a0["psi"])])
            cosines.append(float(heading @ d / np.linalg.norm(d)))
    assert len(cosines) >= 50, f"too few moving agent-steps ({len(cosines)})"
    assert float(np.mean(cosines)) > 0.98
