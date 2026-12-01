"""Generate every scenario's SUMO files once, before launching parallel jobs.

t.sumocfg (and the route files) are not tracked, so a fresh checkout builds
them on the first reset of each scenario. Jobs started together would build
the same files concurrently. Run this once, serially, first:

    python tools/prepare_scenarios.py            # all scenarios
    python tools/prepare_scenarios.py 1b 2 3     # only these
"""

from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

ALL = ["1a", "1b", "1c", "1d", "2", "3", "4", "2_dense", "3_dense", "4_dense"]


def main(names: list[str]) -> None:
    from env.sumo_env import SumoEnv

    for name in names:
        env = SumoEnv(scenario_name=name, ego_maneuver="stem_right", seed=0)
        try:
            env.reset()  # builds the files if missing, then runs one episode start
        finally:
            env.close()
        cfg = os.path.join(env.scenario_dir, "t.sumocfg")
        print(f"{name}: {'ok' if os.path.isfile(cfg) else 'MISSING'}  {cfg}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ALL)
