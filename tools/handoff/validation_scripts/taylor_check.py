"""Accuracy of the first-order step U(xi'_a) - U(xi) ~ grad U . dxi_a on the trained auxiliary critics.

Collects implemented reduced states xi along rule-based episodes of one cell, loads the
auxiliary critic U_phi of every local checkpoint trained on that cell, and reports
  - relative remainder |U(xi'_a) - U(xi) - grad U . dxi_a| / |U(xi'_a) - U(xi)|  (median, p90)
  - agreement of argmax_a [r(xi,a) + gamma * (.)] between first-order and exact differences.
Usage: taylor_check.py REPO SCEN MAN N_EP OUTJSON
"""
import sys, os, glob, json, warnings
warnings.filterwarnings("ignore")
REPO, SCEN, MAN, N, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, torch, torch.nn as nn
from env.sumo_env import SumoEnv
from models.pde.state_builder import ReducedPDEState
from models.pde.dynamics import BehavioralDynamics
from models.pde.local_reward import local_reward
from models.rule_based_policy import RuleBasedTTCPolicy

pde, dyn, pol = ReducedPDEState(), BehavioralDynamics(), RuleBasedTTCPolicy(obs_dim=135)
env = SumoEnv(scenario_name=SCEN, ego_maneuver=MAN); XI = []
for ep in range(N):
    obs, info = env.reset(seed=6000 + ep); XI.append(pde.build(info["built"], info))
    for k in range(500):
        obs, r, te, tr, info = env.step(int(pol.get_action(obs)[0])); XI.append(pde.build(info["built"], info))
        if te or tr:
            break
env.close()
X = torch.tensor(np.array(XI), dtype=torch.float32)
R = torch.stack([local_reward(X, a, dyn) for a in range(5)], 1)
NX = [dyn.one_step(X, a) for a in range(5)]
res = {"cell": f"{SCEN}/{MAN}", "n_states": int(X.shape[0]), "critics": {}}
for ck in sorted(glob.glob(f"results/ablation/tier1/{SCEN}_{MAN}_*_aux_nointent_s*/model_*_aux_{SCEN}_{MAN}.pt")):
    sd = torch.load(ck, map_location="cpu", weights_only=False)
    W = sd["aux_critic"]; H = W["net.0.weight"].shape[0]
    U = nn.Sequential(nn.Linear(79, H), nn.Tanh(), nn.Linear(H, W["net.2.weight"].shape[0]), nn.Tanh(),
                      nn.Linear(W["net.2.weight"].shape[0], W["net.4.weight"].shape[0]))
    U.load_state_dict({k.replace("net.", ""): v for k, v in W.items()})
    gamma = float(sd.get("config", {}).get("gamma", 0.99))
    x = X.clone().requires_grad_(True); u = U(x).squeeze(-1)
    g = torch.autograd.grad(u.sum(), x)[0]
    with torch.no_grad():
        u0 = u.detach(); lin, ex = [], []
        for a in range(5):
            dxi = NX[a] - X
            lin.append((g * dxi).sum(1)); ex.append(U(NX[a]).squeeze(-1) - u0)
        lin, ex = torch.stack(lin, 1), torch.stack(ex, 1)
        rel = ((ex - lin).abs() / (ex.abs() + 1e-8)).flatten().numpy()
        big = ex.abs().flatten().numpy() > np.percentile(ex.abs().numpy(), 50)
        agree = ((R + gamma * lin).argmax(1) == (R + gamma * ex).argmax(1)).float().mean().item()
        agree_U = (lin.argmax(1) == ex.argmax(1)).float().mean().item()
    name = os.path.basename(os.path.dirname(ck))
    res["critics"][name] = dict(rel_med=float(np.median(rel)), rel_p90=float(np.percentile(rel, 90)),
                                rel_med_large=float(np.median(rel[big])), argmax_agree=agree, argmax_agree_U_only=agree_U)
    print(name, res["critics"][name], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
