"""E2-lite: SUMO is relaunched every episode as before, but connects without the 1 s wait."""

import os
import shutil
import time

import pytest

pytestmark = pytest.mark.skipif(
    not (shutil.which("sumo") or os.path.exists(os.path.join(os.environ.get("SUMO_HOME", "/nonexistent"), "bin", "sumo"))),
    reason="SUMO not installed",
)


def test_reset_is_fast_and_leaves_no_process():
    import subprocess

    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1a", ego_maneuver="stem_right", seed=1)
    try:
        env.reset()
        t = time.perf_counter()
        for _ in range(5):
            env.reset()
        per_reset = (time.perf_counter() - t) / 5
    finally:
        env.close()
    # Linux: ~0.08 s (traci.start took ~1.0-1.4 s). Windows starts processes
    # much more slowly (~1.0 s measured on the laptop), so only check there
    # that the reset does not hang.
    import sys
    limit = 0.6 if sys.platform != "win32" else 3.0
    assert per_reset < limit, per_reset
    left = subprocess.run(["pgrep", "-x", "sumo"], capture_output=True, text=True).stdout.split()
    assert not left


def test_second_connection_refused_while_active():
    import traci

    from env.sumo_env import SumoEnv

    env = SumoEnv(scenario_name="1a", ego_maneuver="stem_right", seed=1)
    try:
        env.reset()
        with pytest.raises(traci.TraCIException):
            env._launch_sumo(["sumo"])
    finally:
        env.close()
