"""Scripted ego commands on the car-only cell; report realized one-step acceleration per command.
Usage: brake_probe.py REPO"""
import sys, os, warnings
warnings.filterwarnings("ignore")
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, traci
from env.sumo_env import SumoEnv
env = SumoEnv(scenario_name="1a", ego_maneuver="right_stem", use_intent=False, buildings=True, style_filter=None)
plan = [3] * 45 + [2] * 15 + [3] * 15 + [4] * 4 + [3] * 25 + [1] * 15 + [3] * 20 + [0] * 6
acc = {a: [] for a in range(5)}
for seed in (11, 12, 13):
    obs, info = env.reset(seed=seed)
    for a in plan:
        v0 = traci.vehicle.getSpeed(env.EGO_ID) if env.EGO_ID in traci.vehicle.getIDList() else None
        obs, r, te, tr, info = env.step(a)
        if te or tr or env.EGO_ID not in traci.vehicle.getIDList():
            break
        v1 = traci.vehicle.getSpeed(env.EGO_ID)
        if v0 is not None and v0 > 1.5 and v1 > 0.3:
            acc[a].append((v1 - v0) / env.dt)
env.close()
print("SUMO", traci.__file__.split("/")[-3] if "sumo_v" in traci.__file__ else "default", "ego decel limit (vType)", "dt", env.dt)
for a, nm in enumerate(["STOP", "CREEP", "YIELD", "GO", "ABORT"]):
    x = np.array(acc[a])
    print(f"  {nm:5s} n={len(x):3d} median={np.median(x) if len(x) else float('nan'):+.3f} min={x.min() if len(x) else float('nan'):+.3f} max={x.max() if len(x) else float('nan'):+.3f}")
