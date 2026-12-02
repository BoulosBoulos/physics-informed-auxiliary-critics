"""Probe the environment for the defects listed in the handoff.

Runs a few episodes per cell with the repo's rule-based policy (and a fixed
action sequence), and records measurable symptoms of each defect.
Usage: python -I probe_env.py <repo_copy_dir> <cell> <n_episodes>
"""
import sys, os, json, math
repo = sys.argv[1]
sys.path.insert(0, repo)
os.chdir(repo)
import numpy as np
import traci
from env.sumo_env import SumoEnv
import importlib.util as _u
_spec=_u.spec_from_file_location('rbp', os.path.join(repo,'models','rule_based_policy.py'))
_m=_u.module_from_spec(_spec); _spec.loader.exec_module(_m)
RuleBasedTTCPolicy=_m.RuleBasedTTCPolicy

cell = sys.argv[2]
n_eps = int(sys.argv[3])
scen, man = cell.split("/")
env = SumoEnv(scenario_name=scen, ego_maneuver=man)
pol = RuleBasedTTCPolicy()

stats = {
    "cell": cell, "episodes": 0, "steps": 0,
    "obs_absmax_by_index": None,
    "steps_with_feature_gt_1e3": 0, "steps_with_feature_gt_1e6": 0,
    "ped_steps": 0, "ped_in_crosswalk_code": 0, "ped_near_center_code": 0,
    "ped_in_crosswalk_junction_rel": 0, "ped_near_center_junction_rel": 0,
    "heading_cos_code": [], "heading_cos_fixed": [],
    "ego_missing_at_first_step": 0,
    "pothole_min_dist_ego_to_box_center": [],
    "pothole_center": [],
    "veh_pi_row_when_ego_on_stem_and_agent_on_bar": [],
    "proximity_collisions": 0, "sumo_collisions": 0,
    "outcomes": {"success": 0, "collision": 0, "timeout": 0},
    "first_step_success": 0,
    "top5_slot_with_dcz0_on_out_edge": 0, "top5_slots_filled": 0,
}
absmax = None
jx, jy = None, None
for ep in range(n_eps):
    obs, info = env.reset(seed=5000 + ep)
    jx, jy = env._junction_offset
    if env._has_pothole:
        b = env._pothole_box
        stats["pothole_center"].append([float(b[0].mean()), float(b[1].mean())])
    prev_pos = {}
    min_pot = 1e9
    for t in range(500):
        a, _, _, _ = pol.get_action(obs)
        # heading check: compare code direction with true displacement
        cur = {}
        for vid in traci.vehicle.getIDList():
            cur[vid] = (np.array(traci.vehicle.getPosition(vid)), traci.vehicle.getAngle(vid), traci.vehicle.getSpeed(vid))
        for pid in traci.person.getIDList():
            cur[pid] = (np.array(traci.person.getPosition(pid)), traci.person.getAngle(pid), traci.person.getSpeed(pid))
        obs, r, term, trunc, info = env.step(a)
        if t == 0 and info.get("ego_missing"):
            stats["ego_missing_at_first_step"] += 1
        if t == 0 and info.get("success"):
            stats["first_step_success"] += 1
        stats["steps"] += 1
        o = np.abs(obs.astype(np.float64))
        absmax = o if absmax is None else np.maximum(absmax, o)
        if o.max() > 1e3: stats["steps_with_feature_gt_1e3"] += 1
        if o.max() > 1e6: stats["steps_with_feature_gt_1e6"] += 1
        raw = info["raw_obs"]
        for ag in raw["agents"]:
            p = ag["p"]
            if ag["type"] == "ped":
                stats["ped_steps"] += 1
                if abs(p[0]) < 8.0 and abs(p[1]) < 10.0: stats["ped_in_crosswalk_code"] += 1
                if abs(p[0]) < 12 and abs(p[1]) < 12: stats["ped_near_center_code"] += 1
                if abs(p[0]-jx) < 8.0 and abs(p[1]-jy) < 10.0: stats["ped_in_crosswalk_junction_rel"] += 1
                if abs(p[0]-jx) < 12 and abs(p[1]-jy) < 12: stats["ped_near_center_junction_rel"] += 1
        # heading: displacement over this step vs code direction
        for aid, (p0, ang, spd) in cur.items():
            try:
                if aid in traci.vehicle.getIDList():
                    p1 = np.array(traci.vehicle.getPosition(aid))
                elif aid in traci.person.getIDList():
                    p1 = np.array(traci.person.getPosition(aid))
                else:
                    continue
            except Exception:
                continue
            d = p1 - p0
            if np.linalg.norm(d) < 0.05:
                continue
            d = d / np.linalg.norm(d)
            # v2: the env converts SUMO angles with sumo_angle_to_psi (B1); use the same function
            from state.builder import sumo_angle_to_psi
            psi_code = sumo_angle_to_psi(ang)
            psi_fix = math.pi / 2 - math.radians(ang)
            stats["heading_cos_code"].append(float(d @ np.array([math.cos(psi_code), math.sin(psi_code)])))
            stats["heading_cos_fixed"].append(float(d @ np.array([math.cos(psi_fix), math.sin(psi_fix)])))
        # pothole
        if env._has_pothole:
            b = env._pothole_box
            c = np.array([b[0].mean(), b[1].mean()])
            min_pot = min(min_pot, float(np.linalg.norm(raw["ego"]["p"] - c)))
        # pi_row semantics for vehicles
        try:
            ego_edge = traci.vehicle.getRoadID("ego") if "ego" in traci.vehicle.getIDList() else ""
        except Exception:
            ego_edge = ""
        for ag in raw["agents"]:
            if ag["type"] in ("veh", "cyc"):
                try:
                    ag_edge = traci.vehicle.getRoadID(ag["id"])
                except Exception:
                    continue
                if "stem" in ego_edge and ag_edge in ("left_in", "right_in"):
                    stats["veh_pi_row_when_ego_on_stem_and_agent_on_bar"].append(ag["pi_row"])
        # top-5 slots: d_cz==0 while on an *_out edge
        built = info["built"]
        fa = built["f_agents"]
        for k in range(fa.shape[0]):
            if fa[k, 21] > 0.5:
                stats["top5_slots_filled"] += 1
        for ag in raw["agents"]:
            if ag["type"] in ("veh", "cyc"):
                try:
                    if "out" in traci.vehicle.getRoadID(ag["id"]) and ag["d_cz"] == 0.0:
                        stats["top5_slot_with_dcz0_on_out_edge"] += 1
                except Exception:
                    pass
        if info.get("proximity_collision"): stats["proximity_collisions"] += 1
        if info.get("sumo_collision"): stats["sumo_collisions"] += 1
        if term or trunc:
            if info.get("collision"): stats["outcomes"]["collision"] += 1
            elif info.get("success"): stats["outcomes"]["success"] += 1
            else: stats["outcomes"]["timeout"] += 1
            break
    if env._has_pothole:
        stats["pothole_min_dist_ego_to_box_center"].append(min_pot)
    stats["episodes"] += 1
env.close()

def summ(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0: return None
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x))}
stats["heading_cos_code"] = summ(stats["heading_cos_code"])
stats["heading_cos_fixed"] = summ(stats["heading_cos_fixed"])
pr = stats["veh_pi_row_when_ego_on_stem_and_agent_on_bar"]
stats["veh_pi_row_when_ego_on_stem_and_agent_on_bar"] = {"n": len(pr), "values": sorted(set(pr))}
names = (["v","a","psi_dot","psi","jerk","yaw_acc"] +
         ["d_stop","d_cz","d_exit","kappa","e_y","e_psi","w_lane","g0","g1","g2","rho0","rho1"] +
         ["alpha_cz","alpha_cross","d_occ","dt_seen","sigma_percep","n_occ"])
agent_names = ["dx","dy","dvx","dvy","dpsi","v_i","a_i","d_cz_i","d_exit_i","tau_i","dtau_i","t_cpa","d_cpa","TTC_i","chi","pi_row","nu","sigma","t0","t1","t2","mask"]
for k in range(5):
    names += [f"ag{k}_{n}" for n in agent_names]
names += ["d_pothole"]
top = np.argsort(-absmax)[:12]
stats["obs_absmax_by_index"] = {names[i]: float(absmax[i]) for i in top}
print(json.dumps(stats, indent=1))
