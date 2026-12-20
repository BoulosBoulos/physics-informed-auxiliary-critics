"""Follow-up statistics (docs/FOLLOWUP_V2.md): grids A-D on top of the v2 runs.

Families (Welch t-test, Holm within each family and metric, Cohen's d with
pooled SD, percentile bootstrap CIs over runs, 1000 resamples, seed 12345):
  main      5 physics methods vs DRPPO x 6 cells (30). Eikonal from A (E5 code);
            in 1a/stem_right, 2/stem_right and 2/stem_left 10 runs per method
            (v2 seeds + D seeds), elsewhere the 5 v2-seed runs.
  repl      the same comparisons in the D seeds alone (15, three cells).
  ablation  actor KL off vs on, Soft-HJB and Eikonal, in 1a/stem_right,
            1b/stem_right, 2/stem_left (6). KL on: v2 Soft-HJB, A Eikonal.
  tau       tau_soft 0.1 vs 1.0 and 0.1 vs DRPPO, Soft-HJB and Fusion, three
            cells, v2 seeds (12).
Eikonal diagnostics: final mean T at success-terminal and collision states.

Usage (repo root): python analysis/paper_v2_followup_stats.py results_v2 results_v2_stochastic \
    results_v2_fu results_v2_fu_stochastic paper_v2_fu_out
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

V2, V2S, FU, FUS, OUT = sys.argv[1:6]
os.makedirs(OUT, exist_ok=True)
DT = 0.1
CELLS = ["1a_stem_right", "1b_stem_right", "2_stem_right", "2_stem_left", "2_dense_right_left", "3_right_left"]
D_CELLS = ["1a_stem_right", "2_stem_right", "2_stem_left"]
PHYS = ["hjb_aux", "cbf_aux", "soft_hjb_aux", "eikonal_aux", "fusion_aux"]
SEEDS_V2 = [42, 123, 456, 789, 999]
SEEDS_D = [111, 222, 333, 444, 555]
METRICS = ["success", "collision", "time_to_pass", "policy_entropy", "train_success",
           "success_sto", "collision_sto"]


def _eval(f):
    e = pd.read_csv(f)
    assert len(e) == 300, (f, len(e))
    ts = e["terminal_state"]
    assert ts.isin(["success", "collision", "timeout"]).all(), f
    succ = ts == "success"
    return succ.mean(), (ts == "collision").mean(), (e.loc[succ, "episode_length"] * DT).mean() if succ.any() else np.nan


def run(root, sroot, rel, learned=True):
    d = os.path.join(root, rel)
    s, c, t = _eval(os.path.join(d, "eval_metrics.csv"))
    out = {"success": s, "collision": c, "time_to_pass": t}
    if learned:
        m = pd.read_csv(os.path.join(d, "metrics.csv"))
        m = m[m.total_steps > 300_000]
        out["policy_entropy"] = m["L_entropy"].mean()
        out["train_success"] = m["n_successes"].sum() / m["n_episodes"].sum()
        s2, c2, _ = _eval(os.path.join(sroot, rel, "eval_metrics.csv"))
        out["success_sto"], out["collision_sto"] = s2, c2
        if "eikonal" in rel:
            tr = [f for f in os.listdir(d) if f.startswith("train_eikonal_aux_") and f.endswith(".csv")]
            t_ = pd.read_csv(os.path.join(d, tr[0])).iloc[-1]
            out["T_succ"], out["T_coll"], out["alm_lambda"] = t_.mean_T_succ, t_.mean_T_coll, t_.alm_lambda
    return out


rows = []
for cell in CELLS:
    for m in ["drppo"] + PHYS + ["rule_based", "rule_based_row"]:
        learned = not m.startswith("rule")
        for s in SEEDS_V2:
            rel = os.path.join("tier1", f"{cell}_{m}_s{s}")
            if m == "eikonal_aux":
                rows.append({"src": "A", "cell": cell, "method": m, "seed": s, **run(FU, FUS, rel)})
                rows.append({"src": "v2_bug", "cell": cell, "method": m, "seed": s, **run(V2, V2S, rel)})
            else:
                rows.append({"src": "v2", "cell": cell, "method": m, "seed": s, **run(V2, V2S, rel, learned)})
        if cell in D_CELLS:
            for s in SEEDS_D:
                rel = os.path.join("tier1", f"{cell}_{m}_s{s}")
                rows.append({"src": "D", "cell": cell, "method": m, "seed": s, **run(FU, FUS, rel, learned)})
for cell in ["1a_stem_right", "1b_stem_right", "2_stem_left"]:
    for m in ["soft_hjb_aux", "eikonal_aux"]:
        for s in SEEDS_V2:
            rel = os.path.join("c2_actor_kl", f"{cell}_{m}_nokl_s{s}")
            if cell == "1a_stem_right":
                src, root, sroot = "C", FU, FUS
            elif m == "eikonal_aux":
                src, root, sroot = "A", FU, FUS
            else:
                src, root, sroot = "v2", V2, V2S
            rows.append({"src": src, "cell": cell, "method": m + "_nokl", "seed": s, **run(root, sroot, rel)})
for cell in D_CELLS:
    for m in ["soft_hjb_aux", "fusion_aux"]:
        for s in SEEDS_V2:
            rel = os.path.join("tau01", f"{cell}_{m}_s{s}")
            rows.append({"src": "B", "cell": cell, "method": m + "_tau01", "seed": s, **run(FU, FUS, rel)})
runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(OUT, "runs.csv"), index=False)

rng = np.random.default_rng(12345)


def boot_diff_ci(a, b, n=1000):
    da = rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
    db = rng.choice(b, size=(n, len(b)), replace=True).mean(axis=1)
    return np.percentile(da - db, 2.5), np.percentile(da - db, 97.5)


def cohens_d(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0


def welch(a, b):
    if np.var(a) == 0 and np.var(b) == 0:
        return 1.0 if a.mean() == b.mean() else 0.0
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def holm(p):
    p = np.asarray(p, float)
    adj, run_, m = np.empty(len(p)), 0.0, len(p)
    for i, k in enumerate(np.argsort(p)):
        run_ = max(run_, min(1.0, (m - i) * p[k]))
        adj[k] = run_
    return adj


def sel(cell, method, srcs):
    return runs[(runs.cell == cell) & (runs.method == method) & runs.src.isin(srcs)]


def family(name, pairs):
    """pairs: list of (cell, label, x_frame, y_frame); compares x - y."""
    out = []
    for k in METRICS:
        block = []
        for cell, label, X, Y in pairs:
            x, y = X[k].dropna().values.astype(float), Y[k].dropna().values.astype(float)
            if len(x) < 2 or len(y) < 2:
                continue
            lo, hi = boot_diff_ci(x, y)
            block.append({"family": name, "metric": k, "cell": cell, "comparison": label, "n_x": len(x),
                          "n_y": len(y), "mean_x": x.mean(), "mean_y": y.mean(), "diff": x.mean() - y.mean(),
                          "diff_lo": lo, "diff_hi": hi, "p": welch(x, y), "d": cohens_d(x, y)})
        for b, a in zip(block, holm([b["p"] for b in block])):
            b["p_holm"], b["sig"] = a, a < 0.05
        out += block
    return out


tests = []
main_src = lambda cell: ["v2", "A", "D"] if cell in D_CELLS else ["v2", "A"]
tests += family("main", [(c, f"{m} vs drppo", sel(c, m, main_src(c)), sel(c, "drppo", main_src(c)))
                         for c in CELLS for m in PHYS])
tests += family("repl", [(c, f"{m} vs drppo", sel(c, m, ["D"]), sel(c, "drppo", ["D"]))
                         for c in D_CELLS for m in PHYS])
tests += family("ablation", [(c, f"{m} KL off vs on", sel(c, m + "_nokl", ["v2", "A", "C"]),
                              sel(c, m, ["v2", "A"]))
                             for c in ["1a_stem_right", "1b_stem_right", "2_stem_left"]
                             for m in ["soft_hjb_aux", "eikonal_aux"]])
tests += family("tau", [p for c in D_CELLS for m in ["soft_hjb_aux", "fusion_aux"] for p in (
    (c, f"{m} tau0.1 vs tau1", sel(c, m + "_tau01", ["B"]), sel(c, m, ["v2"])),
    (c, f"{m} tau0.1 vs drppo", sel(c, m + "_tau01", ["B"]), sel(c, "drppo", ["v2"])))])
tests = pd.DataFrame(tests)
tests.to_csv(os.path.join(OUT, "tests.csv"), index=False)

summ = runs.groupby(["src", "cell", "method"])[METRICS + ["T_succ", "T_coll", "alm_lambda"]].agg(["mean", "std", "count"])
summ.to_csv(os.path.join(OUT, "summary.csv"))
print("runs", len(runs), "tests", len(tests))
