"""1 s prediction error of the surrogate f_a against SUMO, per rel_motion mode (B14).

Runs the rule-based policy (with 30 % random STOP/CREEP/GO so both braking and
accelerating histories occur) on the six core cells, rolls f_a forward 10 steps
from each state with the actions actually taken, and compares each tracked
agent's predicted relative position (dx, dy) with where SUMO put it, matched by
agent id. Also reports a no-motion baseline and, in conflict states
(TTC_min < 5 s), how often STOP predicts a larger TTC_min than GO.

Usage (from the repository root, SUMO_HOME set):
    PYTHONPATH=. python tools/validation/fa_error.py [seed=4242] [episodes_per_cell=8]
"""
import sys, numpy as np, torch
from collections import defaultdict
from env.sumo_env import SumoEnv
from models.pde.state_builder import ReducedPDEState
from models.pde.dynamics import BehavioralDynamics
from models.rule_based_policy import RuleBasedTTCPolicy

H = 10  # steps = 1 s
CELLS = [("1a","stem_right"),("1b","stem_right"),("2","stem_right"),("2","stem_left"),("2_dense","right_left"),("3","right_left")]
pol, xb = RuleBasedTTCPolicy(), ReducedPDEState()
modes = {m: BehavioralDynamics(rel_motion=m) for m in ("none","translate","translate_rotate")}
err = defaultdict(list)      # (mode, type) -> errors
ttc_diff = defaultdict(list) # mode -> |TTC'(GO)-TTC'(STOP)| min over slots
rng = np.random.default_rng(0)
for sc, man in CELLS:
    env = SumoEnv(scenario_name=sc, ego_maneuver=man, seed=int(sys.argv[1]) if len(sys.argv)>1 else 4242)
    for ep in range(int(sys.argv[2]) if len(sys.argv)>2 else 8):
        obs, info = env.reset(); traj = []
        while True:
            a = pol.get_action(obs)[0]
            # explore a little so both GO and STOP histories occur
            if rng.random() < 0.3: a = int(rng.choice([0, 1, 3]))
            built = info.get("built")
            obs, _, term, trunc, info2 = env.step(a)
            if built is not None:
                ags = info["raw_obs"]["agents"]; order = built["agent_order"]
                ids = [ags[i]["id"] for i in order[:3]]
                types = [ags[i]["type"] for i in order[:3]]
                traj.append((xb.build(built, info), a, ids, types))
            info = info2
            if term or trunc: break
        for t in range(len(traj) - H):
            xi0, _, ids0, types0 = traj[t]
            acts = [traj[t + k][1] for k in range(H)]
            xiH, _, idsH, _ = traj[t + H]
            for mname, dyn in modes.items():
                x = torch.tensor(xi0).unsqueeze(0)
                for a in acts:
                    x = dyn.one_step(x, a)
                x = x[0].numpy()
                for k, aid in enumerate(ids0):
                    if aid not in idsH: continue
                    j = idsH.index(aid)
                    pred = x[12 + 22 * k: 14 + 22 * k]; true = xiH[12 + 22 * j: 14 + 22 * j]
                    err[(mname, types0[k])].append(float(np.linalg.norm(pred - true)))
            # no-motion baseline: relative position unchanged
            for k, aid in enumerate(ids0):
                if aid in idsH:
                    j = idsH.index(aid)
                    err[("no_motion", types0[k])].append(float(np.linalg.norm(xi0[12+22*k:14+22*k] - xiH[12+22*j:14+22*j])))
            # action sensitivity of predicted TTC_min, conflict states only
            if xi0[7] < 5.0:
                x = torch.tensor(xi0).unsqueeze(0)
                for mname, dyn in modes.items():
                    ttc_diff[mname].append(float(dyn.one_step(x, 0)[0, 7] - dyn.one_step(x, 3)[0, 7]))
    env.close()
print(f"{'mode':18s} " + " ".join(f"{t:>14s}" for t in ("veh","ped","cyc")) + "   (median / mean 1 s position error, m; n)")
for m in ("no_motion","none","translate","translate_rotate"):
    row = []
    for t in ("veh","ped","cyc"):
        e = err[(m,t)]
        row.append(f"{np.median(e):5.2f}/{np.mean(e):5.2f} n={len(e):<4d}" if e else "      -       ")
    print(f"{m:18s} " + " ".join(row))
for m, d in ttc_diff.items():
    d = np.array(d); print(f"TTC_min'(STOP) - TTC_min'(GO), conflict states (TTC_min<5 s), {m:16s}: share > 0: {100*(d>1e-6).mean():5.1f}%  median {np.median(d):.3f} s  (n={len(d)})")
