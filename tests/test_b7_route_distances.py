"""B7: d_stop, d_cz and d_exit follow the ego's real route, monotonically."""

import os
import shutil

import pytest

pytestmark = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


def _go_episode(maneuver):
    import traci
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1d", ego_maneuver=maneuver, seed=9)  # no other road users
    rows = []
    try:
        _, info = env.reset()
        exit_edge = env._ego_exit_edge
        exit_len = traci.lane.getLength(f"{exit_edge}_0")
        for _ in range(300):
            _, _, term, trunc, info = env.step(3)
            if env.EGO_ID not in traci.vehicle.getIDList():
                break
            edge = traci.vehicle.getRoadID(env.EGO_ID)
            pos = traci.vehicle.getLanePosition(env.EGO_ID)
            lane_len = traci.lane.getLength(traci.vehicle.getLaneID(env.EGO_ID))
            ref_exit = None
            if not edge.startswith(":"):
                ref_exit = traci.simulation.getDistanceRoad(edge, pos, exit_edge, exit_len, isDriving=True)
            g = info["raw_obs"]["geom"]
            rows.append(dict(edge=edge, rem=lane_len - pos, ref_exit=ref_exit, **{k: g[k] for k in ("d_stop", "d_cz", "d_exit")}))
            if term or trunc:
                break
    finally:
        env.close()
    return rows, env._ego_start_edge, exit_edge


@pytest.mark.parametrize("maneuver", ["stem_right", "stem_left", "left_right", "right_stem"])
def test_route_distances(maneuver):
    rows, start_edge, exit_edge = _go_episode(maneuver)
    assert len(rows) > 20
    on_start = [r for r in rows if r["edge"] == start_edge]
    after = [r for r in rows if r["edge"] != start_edge]
    assert on_start and after, "ego should drive from its start edge through the junction"

    # d_stop is the remaining length of the approach lane (0 at the stop line), and d_cz = d_stop
    assert all(abs(r["d_stop"] - r["rem"]) < 0.5 for r in on_start)
    assert all(r["d_stop"] == 0.0 and r["d_cz"] == 0.0 for r in after)
    assert all(r["d_cz"] == r["d_stop"] for r in rows)

    # d_exit never increases (v1: jumped from ~0 in the junction to 50-60 m on the exit edge)
    d_exit = [r["d_exit"] for r in rows]
    assert all(b <= a + 1e-6 for a, b in zip(d_exit, d_exit[1:]))
    # and matches SUMO's route distance wherever SUMO can compute it
    refs = [(r["d_exit"], r["ref_exit"]) for r in rows if r["ref_exit"] is not None and r["ref_exit"] >= 0]
    assert refs and all(abs(a - b) < 0.5 for a, b in refs)
    # the junction is crossed with d_exit strictly decreasing through the internal lanes
    internal = [r["d_exit"] for r in rows if r["edge"].startswith(":")]
    assert internal and all(b < a for a, b in zip(internal, internal[1:]))
