"""B13: pedestrians start at the intended distance from the junction, and apart."""

from scenario.behavior_sampler import PED_MIN_START_GAP, _ped_clear_start

import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


def _arrival_time(maneuver, dist, speed=1.2, seed=3):
    """Force ped0 onto `maneuver`, starting `dist` m from the junction; return (arrival, intended)."""
    import traci
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1b", ego_maneuver="stem_right", seed=seed)
    orig = env._behavior_sampler.sample

    def sample(*a, **k):
        cfg = orig(*a, **k)
        pb = cfg.pedestrian
        pb.maneuver = maneuver
        pb.route_edges = "left_in right_out" if maneuver == "cross_left_right" else "right_out left_in"
        pb.depart_dist, pb.ped_speed = dist, speed
        pb.stop_midway = pb.hesitant = False
        return cfg

    env._behavior_sampler.sample = sample
    arrival = None
    try:
        env.reset()
        depart = env._behavior.pedestrian.depart_time
        for _ in range(400):
            env.step(0)  # ego waits
            if "ped0" in traci.person.getIDList() and traci.person.getRoadID("ped0").startswith(":"):
                arrival = traci.simulation.getTime()
                break
    finally:
        env.close()
    from scenario.behavior_sampler import PED_EFFECTIVE_SPEED

    return arrival, depart + dist / (PED_EFFECTIVE_SPEED * speed)


@pytest.mark.parametrize("maneuver", ["cross_left_right", "cross_right_left"])
@pytest.mark.parametrize("dist", [6.0, 20.0])
def test_reaches_junction_on_time(maneuver, dist):
    arrival, intended = _arrival_time(maneuver, dist)
    assert arrival is not None, "pedestrian never reached the junction"
    assert abs(arrival - intended) <= 1.0, (arrival, intended)


def test_dense_pedestrians_start_apart():
    import traci
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="2_dense", ego_maneuver="stem_right", seed=17)
    starts = 0
    try:
        for _ in range(12):
            env.reset()
            seen = set(traci.person.getIDList())
            for _ in range(40):  # all pedestrians depart within ~3 s
                env.step(0)
                now = traci.person.getIDList()
                for pid in now:
                    if pid in seen:
                        continue
                    p = np.asarray(traci.person.getPosition(pid))
                    for other in now:
                        if other != pid:
                            q = np.asarray(traci.person.getPosition(other))
                            assert np.linalg.norm(p - q) >= 2.0, (pid, other)
                    starts += 1
                seen |= set(now)
    finally:
        env.close()
    assert starts >= 12


def test_clear_start_unit():
    # another pedestrian starts 10 m out at t=0, walking 1.0 m/s; ours departs at t=2 s
    # (it is then ~8.2 m out); our wish of 8.0 m must move at least 2.5 m away from it
    d = _ped_clear_start(8.0, 2.0, 1.0, [(10.0, 0.0, 1.0)], 2.0, 37.0)
    assert abs(d - 8.2) >= PED_MIN_START_GAP
    # the other departs later: compare when it appears
    d = _ped_clear_start(15.0, 0.0, 1.0, [(13.2, 2.0, 1.0)], 2.0, 37.0)
    assert abs((d - 0.9 * 2.0) - 13.2) >= PED_MIN_START_GAP
    # nothing nearby: unchanged
    assert _ped_clear_start(5.0, 0.0, 1.0, [(30.0, 0.0, 1.0)], 2.0, 37.0) == 5.0
