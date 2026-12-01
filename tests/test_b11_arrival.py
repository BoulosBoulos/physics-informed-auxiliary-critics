"""B11: success only on arrival; a lost ego is flagged, not counted as success."""

import os
import shutil

import pytest

pytestmark = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


def test_go_episode_succeeds_on_arrival():
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1d", ego_maneuver="stem_right", seed=9)
    try:
        env.reset()
        for _ in range(300):
            _, _, term, trunc, info = env.step(3)
            if term or trunc:
                break
    finally:
        env.close()
    assert term and not trunc
    assert info["success"] and info["ego_arrived"] and not info["ego_lost"]
    assert info["raw_obs"]["geom"]["d_exit"] == 0.0


def test_removed_ego_is_lost_not_success():
    import traci
    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1d", ego_maneuver="stem_right", seed=9)
    try:
        env.reset()
        for _ in range(5):
            env.step(3)
        traci.vehicle.remove(env.EGO_ID)  # disappears without arriving
        _, _, term, trunc, info = env.step(3)
    finally:
        env.close()
    assert not info["success"] and info["ego_lost"] and not info["timeout"]
    assert trunc and not term


def test_eval_classifies_lost_ego():
    from experiments.pde.eval import _classify_terminal_state

    assert _classify_terminal_state({"ego_lost": True}, False, True) == "ego_lost"
    assert _classify_terminal_state({"success": True}, True, False) == "success"
