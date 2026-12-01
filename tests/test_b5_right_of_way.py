"""B5: pi_ROW = 0.8 means the agent has priority over the ego, fixed per episode."""

import os
import shutil

import pytest

from env.sumo_env import PI_ROW_AGENT, PI_ROW_EGO, PI_ROW_NONE, vehicle_priority_over_ego


@pytest.mark.parametrize(
    "maneuver, route, edge, expected",
    [
        # ego from the stem yields to the bar
        ("stem_right", ["right_in", "left_out"], "right_in", PI_ROW_AGENT),
        ("stem_left", ["left_in", "right_out"], "left_in", PI_ROW_AGENT),
        ("stem_right", ["stem_in", "left_out"], "stem_in", PI_ROW_NONE),
        # the value does not change when the agent enters the junction...
        ("stem_right", ["right_in", "left_out"], ":center_0_0", PI_ROW_AGENT),
        # ...and is neutral once it has left
        ("stem_right", ["right_in", "left_out"], "left_out", PI_ROW_NONE),
        # ego on the bar has priority over the stem
        ("left_right", ["stem_in", "right_out"], "stem_in", PI_ROW_EGO),
        ("right_left", ["stem_in", "left_out"], "stem_in", PI_ROW_EGO),
        ("left_stem", ["stem_in", "left_out"], "stem_in", PI_ROW_EGO),
        ("left_right", ["right_in", "left_out"], "right_in", PI_ROW_NONE),
        # ego turning left into the stem yields to oncoming bar traffic
        ("right_stem", ["left_in", "right_out"], "left_in", PI_ROW_AGENT),
        ("right_stem", ["right_in", "left_out"], "right_in", PI_ROW_NONE),
        # ego turning right into the stem does not
        ("left_stem", ["right_in", "left_out"], "right_in", PI_ROW_NONE),
        # a vehicle turning left from the bar yields to an ego coming from left_in
        ("left_right", ["right_in", "stem_out"], "right_in", PI_ROW_EGO),
        ("left_stem", ["right_in", "stem_out"], "right_in", PI_ROW_EGO),
        # but not to an ego coming the same way (right_in)
        ("right_left", ["right_in", "stem_out"], "right_in", PI_ROW_NONE),
    ],
)
def test_priority_rules(maneuver, route, edge, expected):
    assert vehicle_priority_over_ego(maneuver, route, edge) == expected


needs_sumo = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


def _drive_past_parked_car(maneuver, car_route, back_from_end=6.0):
    """Ego drives GO through the junction past a car parked near the end of car_route[0]."""
    import traci
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1d", ego_maneuver=maneuver, seed=5)  # 1d: no other road users
    rows = []
    try:
        env.reset()
        traci.route.add("parked_route", car_route)
        lane_len = traci.lane.getLength(f"{car_route[0]}_1")
        traci.vehicle.add("parked", "parked_route", typeID="CarOther",
                          departPos=str(lane_len - back_from_end), departLane="1")
        traci.vehicle.setSpeedMode("parked", 0)
        traci.vehicle.setSpeed("parked", 0.0)
        for _ in range(200):
            _, _, term, trunc, info = env.step(3)
            car = [a for a in info["raw_obs"]["agents"] if a["id"] == "parked"]
            rows.append((info["row_penalty"], car[0]["pi_row"] if car else None,
                         info["raw_obs"]["ego"]["v"], info["raw_obs"]["geom"]["d_cz"]))
            if term or trunc:
                break
    finally:
        env.close()
    return rows


@needs_sumo
def test_penalty_fires_when_stem_ego_enters_ahead_of_bar_car():
    rows = _drive_past_parked_car("stem_right", ["right_in", "left_out"])
    pis = {r[1] for r in rows if r[1] is not None}
    assert pis == {PI_ROW_AGENT}, pis
    fired = [r for r in rows if r[0]]
    assert fired, "ROW penalty never fired"
    assert all(v > 1.0 and d_cz < 3.0 for _, _, v, d_cz in fired)


@needs_sumo
def test_no_penalty_when_bar_ego_passes_stem_car():
    rows = _drive_past_parked_car("left_right", ["stem_in", "right_out"])
    pis = {r[1] for r in rows if r[1] is not None}
    assert pis == {PI_ROW_EGO}, pis
    assert not any(r[0] for r in rows)
