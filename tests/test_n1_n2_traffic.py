"""N1: vehicles ignore right of way with their style's probability.
N2: motorcycles are timed for the ego's real approach speed when pedestrians are present."""

import os
import shutil

import pytest

from scenario.behavior_sampler import BehaviorSampler

_HAS_SUMO = bool(shutil.which("sumo") or os.path.exists(
    os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo")))


@pytest.mark.skipif(not _HAS_SUMO, reason="SUMO not installed")
@pytest.mark.parametrize("p", [0.0, 0.2])
def test_vehicle_type_carries_ignore_probability(p):
    import traci
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1a", ego_maneuver="right_left", seed=5, jm_ignore_fixed=p)
    try:
        env.reset()
        for _ in range(300):
            if env.OTHER_ID in traci.vehicle.getIDList():
                break
            env.step(0)
        assert env.OTHER_ID in traci.vehicle.getIDList()
        t = traci.vehicle.getTypeID(env.OTHER_ID)  # SUMO makes a per-vehicle copy: "<type>@<id>"
        base = t.split("@")[0]
        if p == 0.0:
            assert base == "CarOther"
        else:
            assert base == "CarOther_jm0200"
            # the per-vehicle copy keeps the junction-model parameters
            assert float(traci.vehicletype.getParameter(t, "junctionModel.jmIgnoreFoeProb")) == pytest.approx(p)
            assert float(traci.vehicletype.getParameter(t, "junctionModel.jmIgnoreFoeSpeed")) == SumoEnv.JM_IGNORE_FOE_SPEED
    finally:
        env.close()


def test_motorcycle_timed_for_real_ego_speed():
    s = BehaviorSampler()
    seen = []
    orig = s._compute_conflict_spawn

    def spy(*a, **k):
        seen.append(k["ego_approach_speed"])
        return orig(*a, **k)

    s._compute_conflict_spawn = spy
    for seed in range(20):
        s.rng.seed(seed)
        # bar origin, pedestrians and motorcycles, no cars: every call comes from the motorcycle block
        s.sample(has_car=False, has_ped=True, has_moto=True, has_pothole=False, ego_maneuver="right_left")
    assert seen and all(v == 10.0 for v in seen)
