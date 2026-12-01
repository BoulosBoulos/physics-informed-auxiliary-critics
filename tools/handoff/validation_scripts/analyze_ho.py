"""Point 4: cross-scenario transfer to a cell that adds an unseen agent class.

Per run: SR_in  = stored deterministic evaluation on the training cell (3 seeds x 100 episodes),
         SR_out = deterministic evaluation on the held-out cell (eval_heldout.py, N episodes).
Unit of analysis = training run (n = 5 per method). Welch tests against DRPPO with Holm
correction across every comparison in the table; Cohen's d with pooled SD; t-based 95% CIs.
"""
import sys, glob, json, os
import numpy as np, pandas as pd
from scipy import stats

HO, REPO = sys.argv[1], sys.argv[2]
FROZEN = f"{REPO}/results/tables"
recs = [json.load(open(f)) for f in sorted(glob.glob(f"{HO}/*.json"))]
df = pd.DataFrame(recs)
rows = []
for _, r in df.iterrows():
    run = os.path.dirname(r.ckpt); m = r.method
    src = r.src; sc, mn = ("2_dense", "right_left") if src.startswith("2_dense") else src.split("_", 1)
    ev = pd.read_csv(f"{run}/eval_{m}_{sc}_{mn}.csv")
    det = ev[ev.eval_mode == "deterministic"]
    first = det[det.seed == r.seed0]
    rows.append(dict(transfer=f"{src} -> {r.tgt}", method=m, run=os.path.basename(run), n_out=r.n,
                     sr_in=det.success_rate.mean(), cr_in=det.collision_rate.mean(),
                     sr_in_first=float(first.success_rate.iloc[0]) if len(first) else np.nan,
                     sr_out=r.sr, cr_out=r.cr, len_out=r.mean_len))
R = pd.DataFrame(rows); R["d_sr"] = R.sr_out - R.sr_in; R["d_cr"] = R.cr_out - R.cr_in
pd.set_option("display.width", 250)
print(R.sort_values(["transfer", "method", "run"]).round(3).to_string(index=False))


def ci(x):
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean() - h, x.mean() + h


print("\n=== per transfer and method (mean over runs, t-based 95% CI) ===")
S = []
for (tr, m), g in R.groupby(["transfer", "method"]):
    lo, hi = ci(g.d_sr)
    S.append(dict(transfer=tr, method=m, n=len(g), sr_in=g.sr_in.mean(), sr_out=g.sr_out.mean(),
                  d_sr=g.d_sr.mean(), d_lo=lo, d_hi=hi, cr_in=g.cr_in.mean(), cr_out=g.cr_out.mean(),
                  frac_runs_drop=np.mean(g.d_sr < 0)))
print(pd.DataFrame(S).round(3).to_string(index=False))

print("\n=== method vs DRPPO, Welch on run-level values, Holm across all rows ===")
C = []
for tr, g in R.groupby("transfer"):
    b = g[g.method == "drppo"]
    for m in sorted(set(g.method) - {"drppo"}):
        x = g[g.method == m]
        for metric in ("d_sr", "sr_out"):
            t = stats.ttest_ind(x[metric], b[metric], equal_var=False)
            sp = np.sqrt(((len(x) - 1) * x[metric].var(ddof=1) + (len(b) - 1) * b[metric].var(ddof=1)) / (len(x) + len(b) - 2))
            C.append(dict(transfer=tr, method=m, metric=metric, diff=x[metric].mean() - b[metric].mean(),
                          d=(x[metric].mean() - b[metric].mean()) / sp if sp > 0 else np.nan, p=t.pvalue))
C = pd.DataFrame(C)
for metric in ("d_sr", "sr_out"):
    sub = C[C.metric == metric].sort_values("p").copy(); k = len(sub)
    adj = np.maximum.accumulate([min(1, p * (k - i)) for i, p in enumerate(sub.p)])
    C.loc[sub.index, "p_holm"] = adj
print(C.round(4).to_string(index=False))

print("\n=== is the held-out cell harder? paired over all runs ===")
for tr, g in R.groupby("transfer"):
    w = stats.wilcoxon(g.sr_out, g.sr_in) if len(g) > 5 else None
    print(f"{tr}: mean SR_in={g.sr_in.mean():.3f} SR_out={g.sr_out.mean():.3f} runs dropping={np.mean(g.d_sr < 0):.2f} "
          f"(n={len(g)}) Wilcoxon p={w.pvalue:.2e}" if w else "")

# context: in-cell trained performance on the target cell from the frozen cluster tables
cmpd = pd.read_csv(f"{FROZEN}/all_comparisons.csv"); base = pd.read_csv(f"{FROZEN}/baseline_per_cell_tier1.csv")
print("\nfrozen in-cell success on 2/stem_right (cluster runs, n = 10):",
      dict(drppo=round(float(base[(base.metric == 'success_rate') & (base.scenario == '2') & (base.maneuver == 'stem_right')]['mean'].iloc[0]), 3),
           **{m: round(float(v), 3) for m, v in cmpd[(cmpd.metric == 'success_rate') & (cmpd.scenario == '2') &
                                                     (cmpd.maneuver == 'stem_right')].set_index('method')['mean'].items()}))
R.to_csv(f"{HO}/../heldout_runs.csv", index=False)
