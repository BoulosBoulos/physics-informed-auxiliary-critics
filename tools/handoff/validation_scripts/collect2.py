"""Surrogate-validation collector, two heading conventions.

The environment converts SUMO's navigational angle (0 = north, clockwise) with
psi = radians(angle) and then forms velocity vectors as v * (cos psi, sin psi),
which is the mathematical convention (0 = east, counter-clockwise). This file
records, per transition, the reduced state exactly as training builds it
("impl") and the same state rebuilt from the same raw observation with the
heading converted correctly, psi_math = pi/2 - psi_nav ("corr").

For each convention it stores the surrogate one-step and 1 s open-loop
predictions, identity-matched ground truth from a full all-agent table, and
TTC_min three ways (prediction, truth over the same tracked agents, truth over
all agents). It also records the spread of the predicted TTC_min across the
five actions, which the surrogate structure makes identically zero.

Usage: collect2.py REPO OUTDIR SCEN MAN DRIVER N_EP SEED0 [CKPT]
"""
import sys, os, time, copy, warnings
warnings.filterwarnings("ignore")
REPO, OUT, SCEN, MAN, DRIVER = sys.argv[1:6]
N_EP, SEED0 = int(sys.argv[6]), int(sys.argv[7])
CKPT = sys.argv[8] if len(sys.argv) > 8 else None
sys.path.insert(0, REPO); os.chdir(REPO)

import numpy as np, pandas as pd, torch
from env.sumo_env import SumoEnv
from state.builder import StateBuilder
from models.pde.state_builder import ReducedPDEState
from models.pde.dynamics import BehavioralDynamics

AF = ['dx', 'dy', 'dvx', 'dvy', 'dpsi', 'v', 'a', 'dcz', 'dexit', 'tau', 'dtau',
      'tcpa', 'dcpa', 'ttc', 'chi', 'prow', 'nu', 'sigma', 't_veh', 't_ped', 't_cyc', 'mask']
CMP = ['dx', 'dy', 'dvx', 'dvy', 'v', 'dcz', 'dcpa', 'ttc']
CI = {f: AF.index(f) for f in AF}
H = 10
pde, dyn = ReducedPDEState(), BehavioralDynamics()
slot_builder = StateBuilder(None)                         # top_n = 5, as in training
full_builder = StateBuilder(None); full_builder.top_n = 1000

if DRIVER == "rb":
    from models.rule_based_policy import RuleBasedTTCPolicy
    pol = RuleBasedTTCPolicy(obs_dim=135, device="cpu")
else:
    from models.drppo import DRPPO
    pol = DRPPO.from_checkpoint(CKPT, device="cpu")


def corrected(raw):
    r = copy.deepcopy(raw)
    if "ego" in r and "psi" in r["ego"]:
        r["ego"]["psi"] = np.pi / 2 - float(r["ego"]["psi"])
    for ag in r.get("agents", []):
        ag["psi"] = np.pi / 2 - float(ag.get("psi", 0.0))
    return r


def ttc_min_all(raw):
    """Replica of SumoEnv._compute_ttc_min on a raw observation."""
    ego = raw["ego"]; ttc = 1e6
    v_e = ego["v"] * np.array([np.cos(ego["psi"]), np.sin(ego["psi"])])
    for ag in raw.get("agents", []):
        dp = np.array(ag["p"]) - np.array(ego["p"])
        v_i = ag["v"] * np.array([np.cos(ag["psi"]), np.sin(ag["psi"])])
        dv = v_i - v_e; n = np.linalg.norm(dv) + 1e-6
        t = np.clip(-np.dot(dp, dv) / n ** 2, 0, 3.0)
        d = np.linalg.norm(dp + t * dv)
        ttc = min(ttc, max(d - 2.0, 0) / n)
    return ttc if ttc < 1e5 else 10.0


def ranked_ids(raw, eps):
    pe = np.array(raw.get("ego", {}).get("p", [0, 0])); agents = raw.get("agents", []); sc = []
    for i, ag in enumerate(agents):
        p = np.array(ag.get("p", [0, 0])); v = float(ag.get("v", 0.0)); dcz = float(ag.get("d_cz", 1e6))
        sc.append((dcz / max(v, eps), np.linalg.norm(p - pe) + eps, i))
    sc.sort(key=lambda x: (x[0], x[1]))
    return [agents[s[2]].get("id", "?") for s in sc]


def tables(raw):
    b = full_builder.build(raw); ids = ranked_ids(raw, full_builder.eps)
    n = min(len(ids), b["f_agents"].shape[0])
    return {ids[i]: b["f_agents"][i].astype(np.float64) for i in range(n)}, ids[:n]


def xi_of(raw, built, ttc):
    return pde.build(built, {"ttc_min": ttc, "raw_obs": raw})


def one_step_batched(X, acts):
    out = torch.empty_like(X)
    for a in range(5):
        m = acts == a
        if m.any():
            out[m] = dyn.one_step(X[m], int(a))
    return out


env = SumoEnv(scenario_name=SCEN, ego_maneuver=MAN)
agent_rows, trans_rows = [], []
chk = {"impl_slots": 0, "impl_maxdiff": 0.0, "corr_slots": 0, "corr_maxdiff": 0.0,
       "ttc_impl_vs_env_maxdiff": 0.0, "pred_ttc_action_spread_max": 0.0}
t0 = time.time()
for ep in range(N_EP):
    obs, info = env.reset(seed=SEED0 + ep); pol.reset_hidden()
    beh = getattr(env, "_behavior", None)
    ped_style = getattr(getattr(beh, "pedestrian", None), "style", "none")
    car_style = getattr(getattr(beh, "car", None), "style", "none")
    REC = {k: [] for k in ("xi_i", "xi_c", "tab_i", "tab_c", "ids", "ttc_i", "ttc_c", "egov")}
    ACT, COLL, SUCC = [], [], []

    def record(info):
        raw = info["raw_obs"]; rc = corrected(raw)
        ti, tc = ttc_min_all(raw), ttc_min_all(rc)
        chk["ttc_impl_vs_env_maxdiff"] = max(chk["ttc_impl_vs_env_maxdiff"],
                                             abs(min(ti, 1e3) - min(float(info.get("ttc_min", 10.0)), 1e3)))
        xi_i = xi_of(raw, info["built"], float(info.get("ttc_min", 10.0)))
        xi_c = xi_of(rc, slot_builder.build(rc), tc)
        tab_i, ids = tables(raw); tab_c, ids_c = tables(rc)
        assert ids == ids_c
        for k, v in (("xi_i", xi_i), ("xi_c", xi_c), ("tab_i", tab_i), ("tab_c", tab_c), ("ids", ids),
                     ("ttc_i", ti), ("ttc_c", tc), ("egov", float(raw["ego"]["v"]))):
            REC[k].append(v)

    record(info)
    for k in range(500):
        out = pol.get_action(obs, deterministic=True)
        a = int(out[0] if isinstance(out, tuple) else out)
        obs, r, term, trunc, info = env.step(a)
        record(info); ACT.append(a)
        COLL.append(bool(info.get("collision", False))); SUCC.append(bool(info.get("success", False)))
        if term or trunc:
            break
    T = len(ACT); A = np.array(ACT); nH = max(T - H + 1, 0)
    pred = {}
    for cv in ("i", "c"):
        X = torch.tensor(np.array(REC["xi_" + cv]), dtype=torch.float32)
        P1 = one_step_batched(X[:T], A).numpy()
        PH = None
        if nH > 0:
            cur = X[:nH].clone()
            for j in range(H):
                cur = one_step_batched(cur, A[j:j + nH])
            PH = cur.numpy()
        # structural check: predicted TTC_min identical across the five actions
        allA = torch.stack([dyn.one_step(X[:T], a)[:, 7] for a in range(5)], 1)
        chk["pred_ttc_action_spread_max"] = max(chk["pred_ttc_action_spread_max"],
                                                float((allA.max(1).values - allA.min(1).values).max()))
        pred[cv] = (X.numpy(), P1, PH)
        # identity check of slots against the full table
        for t in range(T + 1):
            for s in range(3):
                blk = pred[cv][0][t, 12 + 22 * s: 34 + 22 * s]
                if blk[21] < 0.5:
                    continue
                ref = REC["tab_" + cv][t][REC["ids"][t][s]]
                chk["impl_slots" if cv == "i" else "corr_slots"] += 1
                key = "impl_maxdiff" if cv == "i" else "corr_maxdiff"
                chk[key] = max(chk[key], float(np.max(np.abs(blk - ref))))

    for t in range(T):
        Xi = pred["i"][0]
        aids = [REC["ids"][t][s] for s in range(3) if Xi[t, 12 + 22 * s + 21] > 0.5]
        coll1s = any(COLL[t:min(T, t + H)])
        tr = dict(cell=f"{SCEN}/{MAN}", driver=DRIVER, ckpt=os.path.basename(os.path.dirname(CKPT)) if CKPT else "",
                  ep=ep, t=t, T=T, a=int(A[t]), ped_style=ped_style, car_style=car_style,
                  ego_v=REC["egov"][t], ego_v_next=REC["egov"][t + 1], n_tracked=len(aids),
                  n_agents=len(REC["ids"][t]), coll_next=COLL[t], succ_next=SUCC[t], coll_within_1s=coll1s)
        for cv in ("i", "c"):
            X, P1, PH = pred[cv]
            tab1 = REC["tab_" + cv][t + 1]
            same1 = [tab1[i][CI["ttc"]] for i in aids if i in tab1]
            tr.update({f"ttc_now_{cv}": REC["ttc_" + cv][t], f"ttc1_pred_{cv}": P1[t, 7],
                       f"ttc1_same_{cv}": min(same1) if same1 else np.nan, f"ttc1_all_{cv}": REC["ttc_" + cv][t + 1]})
            if PH is not None and t < nH:
                tabH = REC["tab_" + cv][t + H]
                sameH = [tabH[i][CI["ttc"]] for i in aids if i in tabH]
                tr.update({f"ttcH_pred_{cv}": PH[t, 7], f"ttcH_same_{cv}": min(sameH) if sameH else np.nan,
                           f"ttcH_all_{cv}": REC["ttc_" + cv][t + H]})
        trans_rows.append(tr)
        for s in range(3):
            o = 12 + 22 * s
            if Xi[t, o + 21] < 0.5:
                continue
            aid = REC["ids"][t][s]
            typ = "veh" if Xi[t, o + 18] > .5 else ("ped" if Xi[t, o + 19] > .5 else "moto")
            row = dict(cell=f"{SCEN}/{MAN}", driver=DRIVER, ep=ep, t=t, slot=s, aid=aid, type=typ,
                       ped_style=ped_style, car_style=car_style, a=int(A[t]), nu=Xi[t, o + CI["nu"]],
                       coll_within_1s=coll1s)
            for cv in ("i", "c"):
                X, P1, PH = pred[cv]
                row[f"ttc0_{cv}"] = X[t, o + CI["ttc"]]
                tn = REC["tab_" + cv][t + 1].get(aid)
                for f in CMP:
                    row[f"{f}_0_{cv}"] = X[t, o + CI[f]]
                    row[f"{f}_p1_{cv}"] = P1[t, o + CI[f]]
                    row[f"{f}_y1_{cv}"] = tn[CI[f]] if tn is not None else np.nan
                if PH is not None and t < nH:
                    th = REC["tab_" + cv][t + H].get(aid)
                    for f in CMP:
                        row[f"{f}_pH_{cv}"] = PH[t, o + CI[f]]
                        row[f"{f}_yH_{cv}"] = th[CI[f]] if th is not None else np.nan
            agent_rows.append(row)
    print(f"[{SCEN}/{MAN} {DRIVER}] ep {ep} T={T} coll={any(COLL)} succ={any(SUCC)} {time.time() - t0:.0f}s", flush=True)

env.close()
os.makedirs(OUT, exist_ok=True)
tag = f"{SCEN}_{MAN}_{DRIVER}" + ("_" + os.path.basename(os.path.dirname(CKPT)) if CKPT else "")
pd.DataFrame(agent_rows).to_csv(f"{OUT}/agents_{tag}.csv.gz", index=False)
pd.DataFrame(trans_rows).to_csv(f"{OUT}/trans_{tag}.csv.gz", index=False)
print("CHECK", tag, chk, f"done {time.time() - t0:.0f}s", flush=True)
