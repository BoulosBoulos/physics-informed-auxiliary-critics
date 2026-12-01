"""What the Eikonal actor-alignment target recommends in conflict states.

pi_eik(a | xi) = softmax(A_eik / tau), A_eik(xi, a) = T(xi) - T(f_a(xi)), exactly as in
models/pde/eikonal_aux_agent.py. States come from rule-based episodes; conflict is judged
by the correctly oriented all-agent TTC_min from the raw SUMO observation.
Usage: physpolicy_check.py REPO SCEN MAN N_EP OUTJSON
"""
import sys, os, glob, json, copy, warnings
warnings.filterwarnings("ignore")
REPO, SCEN, MAN, N, OUT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np, torch, torch.nn.functional as F
from env.sumo_env import SumoEnv
from models.pde.state_builder import ReducedPDEState
from models.pde.dynamics import BehavioralDynamics, compute_one_step_toa_advantages
from models.rule_based_policy import RuleBasedTTCPolicy
from models.pde.eikonal_aux_agent import EikonalAuxAgent


def ttc_corr(raw):
    e = raw["ego"]; pe = np.pi / 2 - e["psi"]; ve = e["v"] * np.array([np.cos(pe), np.sin(pe)]); m = 1e6
    for ag in raw.get("agents", []):
        pa = np.pi / 2 - ag["psi"]; dv = ag["v"] * np.array([np.cos(pa), np.sin(pa)]) - ve
        dp = np.array(ag["p"]) - np.array(e["p"]); n = np.linalg.norm(dv) + 1e-6
        t = np.clip(-dp @ dv / n ** 2, 0, 3); m = min(m, max(np.linalg.norm(dp + t * dv) - 2, 0) / n)
    return m if m < 1e5 else 10.0


pde, dyn, pol = ReducedPDEState(), BehavioralDynamics(), RuleBasedTTCPolicy(obs_dim=135)
env = SumoEnv(scenario_name=SCEN, ego_maneuver=MAN); XI, TC, V = [], [], []
for ep in range(N):
    obs, info = env.reset(seed=6000 + ep)
    for k in range(500):
        XI.append(pde.build(info["built"], info)); TC.append(ttc_corr(info["raw_obs"])); V.append(info["raw_obs"]["ego"]["v"])
        obs, r, te, tr, info = env.step(int(pol.get_action(obs)[0]))
        if te or tr:
            break
env.close()
X = torch.tensor(np.array(XI), dtype=torch.float32); TC = np.array(TC); V = np.array(V)
dcz = X[:, 4].numpy()
conflict = (TC < 3.0) & (dcz < 15.0)            # approaching or inside the conflict zone with a TTC conflict
calm = (TC >= 5.0) & (dcz < 15.0)
res = {"cell": f"{SCEN}/{MAN}", "n_states": int(len(X)), "n_conflict": int(conflict.sum()), "n_calm": int(calm.sum()), "ckpts": {}}
for ck in sorted(glob.glob(f"results/ablation/tier1/{SCEN}_{MAN}_eikonal_aux_nointent_s*/model_eikonal_aux_{SCEN}_{MAN}.pt")):
    ag = EikonalAuxAgent.from_checkpoint(ck, device="cpu")
    with torch.no_grad():
        A = compute_one_step_toa_advantages(ag.aux_critic, X, dyn, detach=True)
        P = F.softmax(A / ag.tau, dim=-1).numpy()
    am = P.argmax(1)
    d = dict(tau=float(ag.tau), pGO_conflict=float(P[conflict, 3].mean()), pGO_calm=float(P[calm, 3].mean()),
             argmaxGO_conflict=float(np.mean(am[conflict] == 3)), argmaxGO_calm=float(np.mean(am[calm] == 3)),
             pSTOP_or_ABORT_conflict=float((P[conflict, 0] + P[conflict, 4]).mean()),
             mean_dist_conflict=[round(float(x), 3) for x in P[conflict].mean(0)])
    res["ckpts"][os.path.basename(os.path.dirname(ck))] = d
    print(os.path.basename(os.path.dirname(ck)), d, flush=True)
json.dump(res, open(OUT, "w"), indent=1)
