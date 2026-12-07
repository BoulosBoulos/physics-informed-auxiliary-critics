"""v2 paper statistics from results_v2/ (C1 main comparison, C2 actor-KL ablation).

Unit of analysis: the training run (n = 5 per method and cell). Per run, the
metrics are computed over its 300 deterministic test episodes. Each physics
method is compared with DRPPO per cell by a two-sided Welch t-test; Holm
correction over the 30 comparisons (5 methods x 6 cells) per metric. C2: KL off
vs KL on (the matching C1 runs), Welch, Holm over the 4 comparisons per metric.
Cohen's d uses the pooled standard deviation. 95 % CIs: percentile bootstrap
over runs, 1000 resamples, seed 12345.

Usage (from the repo root): python analysis/paper_v2_stats.py results_v2 paper_v2_out [results_v2_stochastic]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT, OUT = sys.argv[1], sys.argv[2]
STOCH = sys.argv[3] if len(sys.argv) > 3 else None  # follow-up: stochastic-mode evaluation tree
os.makedirs(OUT, exist_ok=True)
DT = 0.1
CELLS = ["1a_stem_right", "1b_stem_right", "2_stem_right", "2_stem_left", "2_dense_right_left", "3_right_left"]
PHYS = ["hjb_aux", "cbf_aux", "soft_hjb_aux", "eikonal_aux", "fusion_aux"]
LEARNED = ["drppo"] + PHYS
RULES = ["rule_based", "rule_based_row"]
SEEDS = [42, 123, 456, 789, 999]
METRICS = ["success", "collision", "timeout", "time_to_pass", "near_miss_steps", "min_ttc", "return"]
STOCH_METRICS = ["success_sto", "collision_sto", "time_to_pass_sto"]
TRAIN_METRICS = ["policy_entropy", "train_success", "train_go"]


def stoch_metrics(d):
    if STOCH is None:
        return {}
    f = os.path.join(STOCH, os.path.relpath(d, ROOT), "eval_metrics.csv")
    if not os.path.exists(f):
        return {}
    e = pd.read_csv(f)
    assert len(e) == 300, (f, len(e))
    ts = e["terminal_state"]
    succ = ts == "success"
    return {"success_sto": succ.mean(), "collision_sto": (ts == "collision").mean(),
            "time_to_pass_sto": (e.loc[succ, "episode_length"] * DT).mean() if succ.any() else np.nan}


def run_metrics(d):
    e = pd.read_csv(os.path.join(d, "eval_metrics.csv"))
    assert len(e) == 300, (d, len(e))
    ts = e["terminal_state"]
    succ = ts == "success"
    out = {
        "success": succ.mean(),
        "collision": (ts == "collision").mean(),
        "timeout": (ts == "timeout").mean(),
        "time_to_pass": (e.loc[succ, "episode_length"] * DT).mean() if succ.any() else np.nan,
        "near_miss_steps": e["near_miss_steps"].mean(),
        "min_ttc": e["min_ttc"].mean(),
        "return": e["return_total"].mean(),
        "other_states": int((~ts.isin(["success", "collision", "timeout"])).sum()),
    }
    mf = os.path.join(d, "metrics.csv")
    if os.path.exists(mf):  # training log, last 100k steps (stochastic policy)
        t = pd.read_csv(mf)
        t = t[t.total_steps > 300_000]
        out["policy_entropy"] = t["L_entropy"].mean()
        out["train_success"] = t["n_successes"].sum() / t["n_episodes"].sum()
        out["train_go"] = t["action_dist_go"].mean()
    s = glob.glob(os.path.join(d, "eval_*_*.csv"))
    if s:
        a = pd.read_csv(s[0])
        for k in ["action_stop_frac", "action_creep_frac", "action_yield_frac", "action_go_frac",
                  "action_abort_frac", "switching_rate_mean", "row_violations_per_ep_mean"]:
            if k in a:
                out[k] = a[k].mean()
    return out


rows = []
for cell in CELLS:
    for m in LEARNED + RULES:
        for s in SEEDS:
            d = os.path.join(ROOT, "tier1", f"{cell}_{m}_s{s}")
            rows.append({"exp": "C1", "cell": cell, "method": m, "seed": s, **run_metrics(d), **stoch_metrics(d)})
for cell in ["1b_stem_right", "2_stem_left"]:
    for m in ["soft_hjb_aux", "eikonal_aux"]:
        for s in SEEDS:
            d = os.path.join(ROOT, "c2_actor_kl", f"{cell}_{m}_nokl_s{s}")
            rows.append({"exp": "C2", "cell": cell, "method": m + "_nokl", "seed": s, **run_metrics(d), **stoch_metrics(d)})
runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(OUT, "runs.csv"), index=False)
assert (runs["other_states"] == 0).all()

rng = np.random.default_rng(12345)


def boot_ci(x, n=1000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    bs = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def boot_diff_ci(a, b, n=1000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    da = rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
    db = rng.choice(b, size=(n, len(b)), replace=True).mean(axis=1)
    return np.percentile(da - db, 2.5), np.percentile(da - db, 97.5)


def cohens_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else (0.0 if a.mean() == b.mean() else np.inf * np.sign(a.mean() - b.mean()))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if np.var(a) == 0 and np.var(b) == 0:
        return 1.0 if a.mean() == b.mean() else 0.0
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return adj


# summary per method x cell
summ = []
for (exp, cell, m), g in runs.groupby(["exp", "cell", "method"]):
    r = {"exp": exp, "cell": cell, "method": m, "n": len(g)}
    for k in METRICS + TRAIN_METRICS + STOCH_METRICS:
        if k not in g or g[k].isna().all():
            continue
        r[k + "_mean"] = g[k].mean()
        r[k + "_sd"] = g[k].std(ddof=1)
        lo, hi = boot_ci(g[k])
        r[k + "_lo"], r[k + "_hi"] = lo, hi
    for k in ["action_stop_frac", "action_creep_frac", "action_yield_frac", "action_go_frac", "action_abort_frac"]:
        if k in g:
            r[k] = g[k].mean()
    summ.append(r)
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)

# C1 tests
tests = []
c1 = runs[runs.exp == "C1"]
for k in METRICS + TRAIN_METRICS + [k for k in STOCH_METRICS if k in runs]:
    block = []
    for cell in CELLS:
        base = c1[(c1.cell == cell) & (c1.method == "drppo")][k].values
        for m in PHYS:
            x = c1[(c1.cell == cell) & (c1.method == m)][k].values
            lo, hi = boot_diff_ci(x, base)
            block.append({"family": "C1", "metric": k, "cell": cell, "method": m,
                          "mean": np.nanmean(x), "drppo": np.nanmean(base), "diff": np.nanmean(x) - np.nanmean(base),
                          "diff_lo": lo, "diff_hi": hi, "p": welch(x, base), "d": cohens_d(x, base)})
    adj = holm([b["p"] for b in block])
    for b, a in zip(block, adj):
        b["p_holm"] = a
        b["sig"] = a < 0.05
    tests += block
# C2 tests
c2 = runs[runs.exp == "C2"]
for k in METRICS + TRAIN_METRICS + [k for k in STOCH_METRICS if k in runs]:
    block = []
    for cell in ["1b_stem_right", "2_stem_left"]:
        for m in ["soft_hjb_aux", "eikonal_aux"]:
            on = c1[(c1.cell == cell) & (c1.method == m)][k].values
            off = c2[(c2.cell == cell) & (c2.method == m + "_nokl")][k].values
            lo, hi = boot_diff_ci(off, on)
            block.append({"family": "C2", "metric": k, "cell": cell, "method": m,
                          "mean": np.nanmean(off), "drppo": np.nanmean(on), "diff": np.nanmean(off) - np.nanmean(on),
                          "diff_lo": lo, "diff_hi": hi, "p": welch(off, on), "d": cohens_d(off, on)})
    adj = holm([b["p"] for b in block])
    for b, a in zip(block, adj):
        b["p_holm"] = a
        b["sig"] = a < 0.05
    tests += block
tests = pd.DataFrame(tests)
tests.to_csv(os.path.join(OUT, "tests.csv"), index=False)
print("runs", len(runs), "tests", len(tests))
