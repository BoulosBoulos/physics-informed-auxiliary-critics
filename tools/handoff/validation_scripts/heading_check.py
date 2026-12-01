"""Heading convention check: compare each participant's actual one-step displacement with the
velocity direction the code assigns, v*(cos psi, sin psi) with psi = radians(SUMO angle), and with
the correct conversion (sin psi, cos psi). Rule-based driver, seed 9000 + ep.
Usage: heading_check.py REPO N CELL [CELL ...]   (CELL as scen/man)
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
REPO, N, CELLS = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from env.sumo_env import SumoEnv
from models.rule_based_policy import RuleBasedTTCPolicy

cos_impl, cos_corr, kinds = [], [], []
for cell in CELLS:
    sc, mn = cell.split("/")
    env = SumoEnv(scenario_name=sc, ego_maneuver=mn, use_intent=False, buildings=True, style_filter=None)
    pol = RuleBasedTTCPolicy(obs_dim=int(env.observation_space.shape[0]))
    for ep in range(N):
        obs, info = env.reset(seed=9000 + ep); prev = None
        for k in range(500):
            obs, r, te, tr, info = env.step(int(pol.get_action(obs)[0]))
            raw = info["raw_obs"]
            cur = {ag["id"]: (np.array(ag["p"], float), float(ag["psi"]), float(ag["v"]), ag["type"]) for ag in raw["agents"]}
            cur["__ego"] = (np.array(raw["ego"]["p"], float), float(raw["ego"]["psi"]), float(raw["ego"]["v"]), "ego")
            if prev is not None:
                for aid, (p, psi, v, ty) in cur.items():
                    if aid in prev and v > 0.5:
                        d = p - prev[aid][0]
                        if np.linalg.norm(d) < 1e-3:
                            continue
                        d = d / np.linalg.norm(d)
                        cos_impl.append(d @ np.array([np.cos(psi), np.sin(psi)]))
                        cos_corr.append(d @ np.array([np.sin(psi), np.cos(psi)]))
                        kinds.append(ty)
            prev = cur
            if te or tr:
                break
    env.close()
ci, cc, kinds = np.array(cos_impl), np.array(cos_corr), np.array(kinds)
print(f"n={len(ci)} moving participant-steps; mean cos(actual, code)={ci.mean():+.3f}, mean cos(actual, corrected)={cc.mean():+.3f}")
for t in np.unique(kinds):
    m = kinds == t
    print(f"   {t:5s} n={m.sum():6d} code={ci[m].mean():+.3f} corrected={cc[m].mean():+.3f}")
