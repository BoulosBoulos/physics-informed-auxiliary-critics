"""Summarize dual-definition runs and check them against the frozen cluster evaluation.

Usage: analyze_dual.py DUALDIR REPO
"""
import sys, glob, json
import numpy as np, pandas as pd

DD, REPO = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for f in sorted(glob.glob(f"{DD}/dual_*.jsonl")) for l in open(f)]
D = pd.DataFrame(rows)
pd.set_option("display.width", 250)


def g(rec, key, sub):
    x = rec.get(key)
    return x.get(sub) if isinstance(x, dict) else None


for k in ("type", "v", "dx", "dy", "lane", "ego_lane", "contact_same_step"):
    D[f"p_{k}"] = [g(r, "prox", k) for r in rows]
    D[f"c_{k}"] = [g(r, "contact", k) for r in rows]
D["len_env"] = np.where(D.out_env == "collision", D.t_prox.fillna(D.t_end), D.t_end) + 1

out = []
for (tag, cell), d in D.groupby(["tag", "cell"]):
    scen, man = cell.split("/")
    rec = dict(tag=tag, cell=cell, n=len(d))
    for nm, col in (("env", "out_env"), ("contact", "out_contact")):
        for s in ("success", "collision", "timeout"):
            rec[f"{nm}_{s[:2]}"] = round((d[col] == s).mean(), 3)
    # match against the frozen cluster evaluation of the same seeds, if this is a rule-based tag
    if d.method.iloc[0] == "rule_based":
        fs = glob.glob(f"{REPO}/results/tier_1_machine_cmu*/tier1/{scen}_{man}_rule_based_nointent_s42/eval_metrics.csv")
        if fs:
            c = pd.read_csv(fs[0]).drop_duplicates("seed").set_index("seed")
            m = d.set_index("seed").join(c[["terminal_state", "episode_length"]], how="inner")
            rec["match_state"] = f"{int((m.out_env == m.terminal_state).sum())}/{len(m)}"
            rec["match_len"] = f"{int((m.len_env == m.episode_length).sum())}/{len(m)}"
    col = d[d.out_env == "collision"]
    gap = col.t_contact - col.t_prox
    soon = gap.notna() & (gap <= 10)
    rec["env_coll"] = len(col)
    rec["contact_within_1s"] = int(soon.sum())
    rec["no_contact_ego_stopped"] = int((~soon & (col.p_v < 0.5)).sum())
    rec["no_contact_ego_moving"] = int((~soon & (col.p_v >= 0.5)).sum())
    st = col[~soon & (col.p_v < 0.5)]
    rec["med_|dy|_stopped"] = round(float(st.p_dy.abs().median()), 2) if len(st) else None
    rec["contact_later_than_1s"] = int((~soon & (col.out_contact == "collision")).sum())
    extra = d[(d.out_contact == "collision") & (d.out_env != "collision")]
    rec["contact_not_flagged_by_env"] = len(extra)
    out.append(rec)
S = pd.DataFrame(out)
print(S.to_string(index=False))

print("\n=== proximity collisions with no contact within 1 s: who, where, ego state ===")
gap = D.t_contact - D.t_prox
P = D[(D.out_env == "collision") & ~(gap.notna() & (gap <= 10))].copy()
P["ego"] = np.where(P.p_v < 0.5, "stopped", "moving")
print(P.groupby(["tag", "p_type", "p_lane", "ego"]).size().rename("n").reset_index().to_string(index=False))
print("\nlateral offset |dy| and longitudinal dx at the event (no contact within 1 s):")
print(P.groupby(["tag", "ego"])[["p_dx", "p_dy"]].agg(lambda s: round(float(np.median(np.abs(s))), 2)).to_string())
print("\n=== contacts the 2 m test misses: where on the ego body ===")
X = D[(D.out_contact == "collision") & (D.out_env != "collision")]
if len(X):
    print(X[["cell", "seed", "c_type", "c_v", "c_dx", "c_dy", "c_lane", "c_ego_lane", "t_contact", "end"]].round(2).to_string(index=False))
print("\n=== collisions under both definitions, ego speed at the env event ===")
B = D[(D.out_env == "collision") & (D.p_contact_same_step == True)]
print(B.groupby("cell").p_v.describe()[["count", "50%"]].round(2).to_string())
