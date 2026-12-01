"""Evaluate a driver under two collision definitions on the same trajectories.

The environment's own test flags a collision when any participant is within d_coll = 2 m of the
ego's SUMO position (the front-bumper centre). Here that test is disabled (d_coll = -1), so the
episode runs on, and both events are logged on one trajectory:
  * proximity : the environment's exact 2 m test, recomputed each step;
  * contact   : a pedestrian inside the ego body (L x W behind the front bumper, heading converted
                correctly) inflated by 0.3 m, or a vehicle body overlapping the ego body
                (oriented rectangles, separating-axis test), or a SUMO-reported collision.
Policies do not see the reward, so up to the first proximity event the trajectory is identical to
the environment's own episode; the outcome under the environment's definition is therefore the
proximity time if it precedes the natural end, and the outcome under contact is read the same way.

Usage: dual_eval.py REPO OUT TAG SCEN MAN DRIVER N SEED0 [METHOD CKPT]
DRIVER is rb or ckpt.
"""
import sys, os, json, time, warnings, importlib
warnings.filterwarnings("ignore")
REPO, OUT, TAG, SCEN, MAN, DRIVER = sys.argv[1:7]
N, SEED0 = int(sys.argv[7]), int(sys.argv[8])
METHOD = sys.argv[9] if len(sys.argv) > 9 else "rule_based"
CKPT = sys.argv[10] if len(sys.argv) > 10 else None
sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
import traci
from env.sumo_env import SumoEnv

D_COLL, R_PED = 2.0, 0.3
CLS = {"drppo": ("models.drppo", "DRPPO"),
       "cbf_aux": ("models.pde.cbf_aux_agent", "CBFAuxAgent"),
       "eikonal_aux": ("models.pde.eikonal_aux_agent", "EikonalAuxAgent"),
       "fusion_aux": ("models.pde.fusion_aux_agent", "FusionAuxAgent")}

env = SumoEnv(scenario_name=SCEN, ego_maneuver=MAN, use_intent=False, buildings=True, style_filter=None)
env.reward_cfg["d_coll"] = -1.0
LAST = {}
if DRIVER == "rb":
    from models.rule_based_policy import RuleBasedTTCPolicy
    pol = RuleBasedTTCPolicy(obs_dim=int(env.observation_space.shape[0]))
elif DRIVER in ("rbfix", "rbfixh"):
    import copy
    from state.builder import StateBuilder
    _sb = StateBuilder(None)

    class GatePol:
        """Same gate as the frozen reference, but collision-course agents (TTC in [0, 0.01]) are
        counted (rbfix); rbfixh additionally recomputes each agent's TTC under the correct heading."""
        def reset_hidden(self):
            pass

        def get_action(self, obs, deterministic=True):
            if DRIVER == "rbfix":
                o = np.asarray(obs, np.float32).ravel(); m = 10.0
                for i in range(5):
                    b = 24 + 22 * i
                    if o[b + 21] >= 0.5 and -1.0 < o[b + 13] < 10.0:
                        m = min(m, float(o[b + 13]))
            else:
                r = copy.deepcopy(LAST["raw"])
                r["ego"]["psi"] = np.pi / 2 - float(r["ego"]["psi"])
                for ag in r.get("agents", []):
                    ag["psi"] = np.pi / 2 - float(ag.get("psi", 0.0))
                m = 10.0
                for row in _sb.build(r)["f_agents"]:
                    if row[21] >= 0.5 and row[13] < 10.0:
                        m = min(m, float(row[13]))
            return (0 if m < 3.0 else 3), 0.0, 0.0, None
    pol = GatePol()
else:
    mod, cn = CLS[METHOD]
    pol = getattr(importlib.import_module(mod), cn).from_checkpoint(CKPT, device="cpu")


def frame(psi_nav):
    phi = np.pi / 2 - float(psi_nav)
    u = np.array([np.cos(phi), np.sin(phi)])
    return u, np.array([-u[1], u[0]])


def corners(pf, u, n, L, W):
    c = pf - 0.5 * L * u
    return [c + sx * 0.5 * L * u + sy * 0.5 * W * n for sx in (-1, 1) for sy in (-1, 1)]


def obb_overlap(A, B, axes):
    for ax in axes:
        pa = [q @ ax for q in A]; pb = [q @ ax for q in B]
        if max(pa) < min(pb) or max(pb) < min(pa):
            return False
    return True


def lane_of(ag):
    try:
        return traci.person.getLaneID(ag["id"]) if ag.get("type") == "ped" else traci.vehicle.getLaneID(ag["id"])
    except Exception:
        return "?"


def size_of(aid):
    try:
        return traci.vehicle.getLength(aid), traci.vehicle.getWidth(aid)
    except Exception:
        return 4.0, 1.8


def describe(ag, pf, u, n, v):
    d = np.array(ag["p"], float) - pf
    return dict(type=ag.get("type"), v=float(v), dx=float(d @ u), dy=float(d @ n), lane=lane_of(ag),
                ego_lane=traci.vehicle.getLaneID(env.EGO_ID), agent_v=float(ag.get("v", 0.0)))


os.makedirs(OUT, exist_ok=True)
fout = open(f"{OUT}/dual_{TAG}.jsonl", "w")
t0 = time.time()
for ep in range(N):
    obs, info = env.reset(seed=SEED0 + ep)
    LAST["raw"] = info.get("raw_obs")
    pol.reset_hidden()
    L, W = traci.vehicle.getLength(env.EGO_ID), traci.vehicle.getWidth(env.EGO_ID)
    rec = dict(tag=TAG, cell=f"{SCEN}/{MAN}", method=METHOD, seed=SEED0 + ep, t_prox=None, t_contact=None)
    end, t_end = "timeout", 500
    for k in range(500):
        a = int(pol.get_action(obs, deterministic=True)[0])
        obs, r, term, trunc, info = env.step(a)
        raw = info["raw_obs"]; LAST["raw"] = raw
        if env.EGO_ID in traci.vehicle.getIDList():
            e = raw["ego"]; pf = np.array(e["p"], float); u, n = frame(e["psi"]); v = float(e["v"])
            if rec["t_prox"] is None:
                near = [ag for ag in raw["agents"] if np.linalg.norm(np.array(ag["p"], float) - pf) < D_COLL]
                if near:
                    ag = min(near, key=lambda q: np.linalg.norm(np.array(q["p"], float) - pf))
                    rec["t_prox"] = k; rec["prox"] = describe(ag, pf, u, n, v)
            if rec["t_contact"] is None:
                A = corners(pf, u, n, L, W)
                for ag in raw["agents"]:
                    d = np.array(ag["p"], float) - pf
                    if ag.get("type") == "ped":
                        hit = (-L - R_PED <= d @ u <= R_PED) and abs(d @ n) <= W / 2 + R_PED
                    else:
                        if np.linalg.norm(d) > 12.0:
                            continue
                        Lj, Wj = size_of(ag["id"]); uj, nj = frame(ag["psi"])
                        hit = obb_overlap(A, corners(np.array(ag["p"], float), uj, nj, Lj, Wj), (u, n, uj, nj))
                    if hit:
                        rec["t_contact"] = k; rec["contact"] = describe(ag, pf, u, n, v); break
            if rec["t_prox"] == k:
                rec["prox"]["contact_same_step"] = rec["t_contact"] is not None and rec["t_contact"] <= k
        if info.get("collision"):
            end, t_end = "sumo_collision", k
            if rec["t_contact"] is None:
                rec["t_contact"] = k; rec["contact"] = dict(type="sumo")
            break
        if info.get("success"):
            end, t_end = "success", k; break
        if term or trunc:
            end, t_end = ("success" if info.get("success") else "timeout"), k; break
    rec.update(end=end, t_end=t_end)
    rec["out_env"] = "collision" if (rec["t_prox"] is not None and rec["t_prox"] <= t_end) or end == "sumo_collision" else end
    rec["out_contact"] = "collision" if (rec["t_contact"] is not None and rec["t_contact"] <= t_end) else end
    fout.write(json.dumps(rec) + "\n"); fout.flush()
fout.close(); env.close()
print("DONE", TAG, f"{time.time() - t0:.0f}s", flush=True)
