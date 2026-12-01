"""Numpy transcription of models/pde/dynamics.py::BehavioralDynamics.one_step,
applied to real reduced states xi collected from the environment.

Reports: (1) whether TTC entries differ across actions; (2) the largest
one-step increments |xi' - xi| per coordinate, split by real vs padded agent
slots; (3) the ROW-penalty firing condition; (4) top-5 selection of exited
vehicles. Usage: python -I probe_surrogate.py <repo_copy_dir> <cell> <n_eps>
"""
import sys, os, json, math
repo = sys.argv[1]
sys.path.insert(0, repo)
os.chdir(repo)
import numpy as np
import traci
import importlib.util as _u
from env.sumo_env import SumoEnv

def _load(name, rel):
    spec = _u.spec_from_file_location(name, os.path.join(repo, rel))
    m = _u.module_from_spec(spec); spec.loader.exec_module(m); return m
rbp = _load("rbp", "models/rule_based_policy.py")
sb = _load("sbm", "models/pde/state_builder.py")

DT, A_BRAKE, A_ABORT, A_GO, V_CREEP, V_MAX, L, EPS, D_SAFE, T_H = 0.1, 5.0, 8.0, 2.0, 1.0, 13.89, 2.5, 1e-6, 2.0, 3.0

def sc(x, eps=0.1):  # _smooth_clamp_nonneg
    return 0.5 * (x + np.sqrt(x ** 2 + eps ** 2)) - eps / 2

def nominal(v, a):
    if a == 0: return np.full_like(v, -A_BRAKE)
    if a == 1: return np.clip(V_CREEP - v, -0.5, 0.5)
    if a == 2: return np.full_like(v, -0.5)
    if a == 3: return np.full_like(v, A_GO)
    return np.full_like(v, -A_ABORT)

def one_step(xi, a):
    xi = xi[None, :] if xi.ndim == 1 else xi
    xn = xi.copy()
    v = xi[:, 0]
    an = nominal(v, a)
    vn = np.clip(v + an * DT, 0.0, V_MAX)
    ds = 0.5 * (v + vn) * DT
    xn[:, 0] = vn; xn[:, 1] = an
    xn[:, 3] = sc(xi[:, 3] - ds); xn[:, 4] = sc(xi[:, 4] - ds); xn[:, 5] = sc(xi[:, 5] - ds)
    kappa = xi[:, 6]
    xn[:, 2] = (vn / L) * np.tan(np.clip(np.arctan(L * kappa), -0.5, 0.5))
    xn[:, 78] = sc(xi[:, 78] - ds)
    ttc_min = np.full(xi.shape[0], 10.0)
    for k in range(3):
        s = 12 + 22 * k
        mask = xi[:, s + 21]
        if mask.sum() < 0.5:
            continue
        dx, dy, dvx, dvy = xi[:, s], xi[:, s + 1], xi[:, s + 2], xi[:, s + 3]
        vi, dcz, dex = xi[:, s + 5], xi[:, s + 7], xi[:, s + 8]
        dxn, dyn = dx + dvx * DT, dy + dvy * DT
        dczn, dexn = sc(dcz - vi * DT), sc(dex - vi * DT)
        xn[:, s], xn[:, s + 1], xn[:, s + 7], xn[:, s + 8] = dxn, dyn, dczn, dexn
        tau_e = xn[:, 4] / (vn + EPS)
        tau_i = dczn / (vi + EPS)
        xn[:, s + 9] = tau_i; xn[:, s + 10] = tau_i - tau_e
        dv2 = dvx ** 2 + dvy ** 2 + EPS
        tcpa = np.clip(-(dxn * dvx + dyn * dvy) / dv2, 0.0, T_H)
        px, py = dxn + tcpa * dvx, dyn + tcpa * dvy
        dcpa = np.sqrt(px ** 2 + py ** 2 + EPS)
        ttc = sc(dcpa - D_SAFE) / np.sqrt(dv2)
        xn[:, s + 11], xn[:, s + 12], xn[:, s + 13] = tcpa, dcpa, ttc
        ttc_min = np.where((mask > 0.5) & (ttc < ttc_min), ttc, ttc_min)
    xn[:, 7] = ttc_min
    return xn

cell = sys.argv[2]; n_eps = int(sys.argv[3])
scen, man = cell.split("/")
env = SumoEnv(scenario_name=scen, ego_maneuver=man)
pol = rbp.RuleBasedTTCPolicy()
builder = sb.ReducedPDEState()
XI = []
row = {"steps": 0, "ego_must_yield_steps": 0, "row_fire_veh": 0, "row_fire_ped": 0,
       "veh_with_row_near_cz": 0, "ped_in_cz_junction_rel_near_cz": 0}
sel = {"selected_slots": 0, "selected_exited_vehicle": 0, "steps_with_gt5_agents": 0,
       "steps_dropped_approaching_while_exited_kept": 0}
outcomes = {"success": 0, "collision": 0, "timeout": 0, "ego_missing_first": 0}
for ep in range(n_eps):
    obs, info = env.reset(seed=6000 + ep)
    jx, jy = env._junction_offset
    for t in range(500):
        XI.append(builder.build(info["built"], info))
        a, _, _, _ = pol.get_action(obs)
        obs, r, term, trunc, info = env.step(a)
        if t == 0 and info.get("ego_missing"): outcomes["ego_missing_first"] += 1
        row["steps"] += 1
        raw, built = info["raw_obs"], info["built"]
        ego = raw["ego"]
        present = "ego" in traci.vehicle.getIDList()
        if present and not info["collision"]:
            ego_edge = traci.vehicle.getRoadID("ego")
            if env._ego_must_yield(ego_edge):
                row["ego_must_yield_steps"] += 1
                near = built["s_geom"][1] < 3.0 and ego["v"] > 1.0
                for ag in raw["agents"]:
                    dist = np.linalg.norm(np.array(ag["p"]) - ego["p"])
                    if dist < 15.0 and near:
                        if ag["type"] == "ped":
                            if abs(ag["p"][0] - jx) < 8 and abs(ag["p"][1] - jy) < 10:
                                row["ped_in_cz_junction_rel_near_cz"] += 1
                            if ag["pi_row"] > 0.5: row["row_fire_ped"] += 1
                        else:
                            try:
                                ae = traci.vehicle.getRoadID(ag["id"])
                            except Exception:
                                ae = ""
                            if ae in ("left_in", "right_in") or ae.startswith(":"):
                                row["veh_with_row_near_cz"] += 1
                            if ag["pi_row"] > 0.5: row["row_fire_veh"] += 1
        # top-5 selection, reproducing state/builder.py ordering
        agents = raw["agents"]
        sc_list = []
        for i, ag in enumerate(agents):
            tau = ag["d_cz"] / max(ag["v"], 1e-6)
            sc_list.append((tau, np.linalg.norm(np.array(ag["p"]) - ego["p"]) + 1e-6, i))
        sc_list.sort(key=lambda x: (x[0], x[1]))
        chosen = [x[2] for x in sc_list[:5]]
        dropped = [x[2] for x in sc_list[5:]]
        def exited(i):
            ag = agents[i]
            if ag["type"] == "ped": return False
            try:
                return "out" in traci.vehicle.getRoadID(ag["id"])
            except Exception:
                return False
        sel["selected_slots"] += len(chosen)
        sel["selected_exited_vehicle"] += sum(exited(i) for i in chosen)
        if dropped:
            sel["steps_with_gt5_agents"] += 1
            if any(not exited(i) for i in dropped) and any(exited(i) for i in chosen):
                sel["steps_dropped_approaching_while_exited_kept"] += 1
        if term or trunc:
            if info.get("collision"): outcomes["collision"] += 1
            elif info.get("success"): outcomes["success"] += 1
            else: outcomes["timeout"] += 1
            break
env.close()

XI = np.array(XI, dtype=np.float64)
res = {"cell": cell, "n_states": int(len(XI)), "row": row, "top5": sel, "outcomes": outcomes}
nexts = [one_step(XI, a) for a in range(5)]
# (1) action dependence of TTC_min and per-agent TTC
ttc_spread = np.max(np.stack([n[:, 7] for n in nexts]), 0) - np.min(np.stack([n[:, 7] for n in nexts]), 0)
res["ttc_min_identical_across_actions_frac"] = float(np.mean(ttc_spread < 1e-9))
# (2) increments in padded vs real slots
pad_ttc, real_ttc, pad_dcpa = [], [], []
for k in range(3):
    s = 12 + 22 * k
    m = XI[:, s + 21] > 0.5
    anyreal = m.any()
    d = nexts[3] - XI
    if anyreal:
        pad_ttc += list(d[~m, s + 13]); real_ttc += list(d[m, s + 13]); pad_dcpa += list(d[~m, s + 12])
res["padded_slot_TTC_increment_one_step"] = (None if not pad_ttc else
    {"n": len(pad_ttc), "min": float(np.min(pad_ttc)), "median": float(np.median(pad_ttc))})
res["real_slot_TTC_increment_one_step_median_abs"] = (None if not real_ttc else float(np.median(np.abs(real_ttc))))
# delta_tau jump between STOP and GO for a near-stationary ego
stopped = XI[:, 0] < 0.05
if stopped.any():
    s = 12
    m = XI[:, s + 21] > 0.5
    sel_idx = stopped & m
    if sel_idx.any():
        jump = np.abs(nexts[3][sel_idx, s + 10] - nexts[0][sel_idx, s + 10])
        res["stopped_ego_delta_tau_GO_minus_STOP"] = {"n": int(sel_idx.sum()), "median": float(np.median(jump)), "max": float(np.max(jump))}
# largest |increment| coordinates under GO
inc = np.abs(nexts[3] - XI).max(0)
top = np.argsort(-inc)[:8]
res["largest_GO_increment_coords"] = {int(i): float(inc[i]) for i in top}
print(json.dumps(res, indent=1))
