"""B8: exited vehicles never displace agents that are still approaching."""

import os
import shutil

import numpy as np
import pytest

from state.builder import StateBuilder

V_IDX = 5  # agent feature index of the agent's own speed


def _agent(aid, p, psi, v, d_cz, exited=False, atype="veh"):
    return {"id": aid, "p": np.array(p, float), "psi": psi, "v": v, "a": 0.0, "type": atype,
            "nu": 1.0, "sigma": 0.1, "sigma_driver": 0.1, "d_cz": d_cz, "d_exit": d_cz + 10.0,
            "chi": 1.0, "pi_row": 0.5, "exited": exited}


def _raw(agents):
    ego = {"p": np.array([50.0, 40.0]), "psi": np.pi / 2, "v": 5.0, "a": 0.0, "psi_dot": 0.0}
    geom = {"d_stop": 9.0, "d_cz": 9.0, "d_exit": 60.0, "kappa": 0.0, "e_y": 0.0, "e_psi": 0.0,
            "w_lane": 3.5, "g_turn": [0, 0, 1], "rho": [0.0, 1.0]}
    return {"ego": ego, "geom": geom, "vis": {}, "agents": agents}


def _slot_speeds(built):
    f = built["f_agents"]
    return [float(f[k, V_IDX]) for k in range(f.shape[0]) if f[k, -1] > 0.5]


def test_exited_vehicles_ranked_last():
    # six approaching agents (speeds 1..6) far away, two exited vehicles right next to the ego
    approaching = [_agent(f"a{k}", (20.0 + 10 * k, 60.0), 0.0, float(k), 30.0) for k in range(1, 7)]
    exited = [_agent("x1", (52.0, 44.0), 0.0, 10.0, 0.0, exited=True),
              _agent("x2", (48.0, 45.0), np.pi, 11.0, 0.0, exited=True)]
    built = StateBuilder().build(_raw(exited + approaching), {"a": 0.0, "psi_dot": 0.0})
    speeds = _slot_speeds(built)
    assert len(speeds) == 5
    assert 10.0 not in speeds and 11.0 not in speeds
    agents = exited + approaching
    assert not any(agents[i]["exited"] for i in built["agent_order"])


def test_exited_vehicle_used_when_slots_are_free():
    agents = [_agent("a1", (30.0, 60.0), 0.0, 3.0, 20.0), _agent("x1", (52.0, 44.0), 0.0, 10.0, 0.0, exited=True)]
    built = StateBuilder().build(_raw(agents), {"a": 0.0, "psi_dot": 0.0})
    assert _slot_speeds(built) == [3.0, 10.0]


def test_collision_course_agent_ranked_before_distant_safe_one():
    # ego heads north at 5 m/s from (50, 40); a1 crosses its path, a2 drives away
    a1 = _agent("a1", (35.0, 55.0), 0.0, 5.0, 15.0)        # heading east toward (50, 55)
    a2 = _agent("a2", (45.0, 42.0), -np.pi / 2, 5.0, 25.0) # close but heading south, moving apart
    built = StateBuilder().build(_raw([a2, a1]), {"a": 0.0, "psi_dot": 0.0})
    assert [a["id"] for a in (a2, a1)][built["agent_order"][0]] == "a1"


@pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)
def test_dense_cell_never_drops_approaching_for_exited():
    from env.sumo_env import SumoEnv
    from models.rule_based_policy import RuleBasedTTCPolicy

    pol = RuleBasedTTCPolicy()
    env = SumoEnv(scenario_name="2_dense", ego_maneuver="right_left", seed=13)
    crowded = 0
    try:
        for _ in range(3):
            obs, info = env.reset()
            while True:
                obs, _, term, trunc, info = env.step(pol.get_action(obs)[0])
                agents = info["raw_obs"]["agents"]
                order = info["built"]["agent_order"]
                if len(agents) > 5:
                    crowded += 1
                    kept_exited = any(agents[i].get("exited") for i in order)
                    dropped_live = any(not agents[i].get("exited") for i in range(len(agents)) if i not in order)
                    assert not (kept_exited and dropped_live)
                if term or trunc:
                    break
    finally:
        env.close()
    assert crowded > 0, "expected steps with more than five agents"
