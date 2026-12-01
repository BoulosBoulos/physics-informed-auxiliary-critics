"""Held-out evaluation of one checkpoint on a target cell, same protocol as the
paper's training-time evaluation: deterministic actions, 500-step cap,
env.reset(seed = SEED0 + episode).

Usage: eval_heldout.py REPO OUTDIR METHOD SRC_TAG CKPT TGT_SCEN TGT_MAN SEED0 N
"""
import sys, os, time, json, warnings, importlib
warnings.filterwarnings("ignore")
REPO, OUT, METHOD, SRC, CKPT, TS, TM = sys.argv[1:8]
SEED0, N = int(sys.argv[8]), int(sys.argv[9])
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from env.sumo_env import SumoEnv

CLS = {"drppo": ("models.drppo", "DRPPO"),
       "cbf_aux": ("models.pde.cbf_aux_agent", "CBFAuxAgent"),
       "eikonal_aux": ("models.pde.eikonal_aux_agent", "EikonalAuxAgent"),
       "fusion_aux": ("models.pde.fusion_aux_agent", "FusionAuxAgent")}
mod, cn = CLS[METHOD]
pol = getattr(importlib.import_module(mod), cn).from_checkpoint(CKPT, device="cpu")
env = SumoEnv(scenario_name=TS, ego_maneuver=TM)
succ = coll = 0; t0 = time.time(); lens = []
for ep in range(N):
    obs, _ = env.reset(seed=SEED0 + ep); pol.reset_hidden(); info = {}
    for k in range(500):
        a, _, _, _ = pol.get_action(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    succ += bool(info.get("success", False)); coll += bool(info.get("collision", False)); lens.append(k + 1)
env.close()
os.makedirs(OUT, exist_ok=True)
rec = dict(method=METHOD, src=SRC, tgt=f"{TS}/{TM}", ckpt=CKPT, seed0=SEED0, n=N,
           sr=succ / N, cr=coll / N, mean_len=float(np.mean(lens)), secs=round(time.time() - t0, 1))
with open(f"{OUT}/{METHOD}_{SRC}_{os.path.basename(os.path.dirname(CKPT))}_to_{TS}_{TM}.json", "w") as f:
    json.dump(rec, f)
print(rec, flush=True)
