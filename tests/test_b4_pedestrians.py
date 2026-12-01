"""B4: pedestrian crossing state, d_cz and scripted styles use junction geometry."""

import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


def _env(seed):
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1b", ego_maneuver="stem_right", seed=seed)
    env.reset()
    return env


def test_pedestrian_on_crossing_has_priority_and_zero_d_cz():
    import traci

    env = _env(seed=31)
    on_crossing, off_crossing = [], []
    try:
        for _ in range(450):
            _, _, term, trunc, info = env.step(0)  # ego waits
            for ag in info["raw_obs"]["agents"]:
                if ag["type"] != "ped":
                    continue
                road = traci.person.getRoadID(ag["id"])
                (on_crossing if road.startswith(":center_c") else off_crossing).append(ag)
            if term or trunc:
                break
    finally:
        env.close()
    assert on_crossing, "no pedestrian reached a crossing"
    assert all(a["pi_row"] == 1.0 and a["d_cz"] == 0.0 for a in on_crossing)
    assert off_crossing and all(a["pi_row"] == 0.5 and a["d_cz"] > 0.0 for a in off_crossing)
    # d_cz shrinks to (almost) 0 as pedestrians reach a crossing: the v1 value
    # was |x| - 5, i.e. >= 33 m everywhere on this map
    assert min(a["d_cz"] for a in off_crossing) < 3.0


def _run_scripted(style, pid, seed, duration=3.0):
    """Force a scripted style on one pedestrian; return its (speed, dist to centre) per step."""
    import traci

    env = _env(seed=seed)
    key = {"ped0": "pedestrian", "ped1": "pedestrian2"}[pid]
    pb = getattr(env._behavior, key)
    if pb is None:
        env.close()
        pytest.skip(f"{pid} not spawned in this episode")
    pb.stop_midway, pb.hesitant = style == "stop_midway", style == "hesitant"
    pb.stop_duration = duration
    trace = []
    try:
        for _ in range(480):
            _, _, term, trunc, _ = env.step(0)
            if pid in traci.person.getIDList():
                p = np.asarray(traci.person.getPosition(pid))
                trace.append((traci.person.getSpeed(pid), float(np.linalg.norm(p - env._junction_offset))))
            elif trace:
                break
            if term or trunc:
                break
    finally:
        env.close()
    return trace, pb.ped_speed


def _longest_run(trace, cond):
    best = cur = 0
    for row in trace:
        cur = cur + 1 if cond(row) else 0
        best = max(best, cur)
    return best


def test_stop_midway_stops_near_junction_for_its_duration():
    trace, _ = _run_scripted("stop_midway", "ped0", seed=31, duration=3.0)
    stopped = _longest_run(trace, lambda r: r[0] < 0.05 and r[1] < 12.5)
    assert 28 <= stopped <= 33, stopped  # 3.0 s at 0.1 s per step
    assert any(r[0] > 0.3 for r in trace[-20:]), "pedestrian should walk on after the stop"


def test_hesitant_applies_to_a_second_pedestrian():
    trace, ped_speed = _run_scripted("hesitant", "ped1", seed=31)
    stopped = _longest_run(trace, lambda r: r[0] < 0.05 and r[1] < 12.5)
    # SUMO varies walking speed slightly (0.25-0.30 for a 0.30 target), so test a band
    creeping = _longest_run(trace, lambda r: 0.15 * ped_speed < r[0] < 0.45 * ped_speed)
    assert 13 <= stopped <= 17, stopped   # 1.5 s
    assert 8 <= creeping <= 12, creeping  # 1.0 s at 30 % speed
