"""Fig. 2 and Tables I-II of the paper, from paper_v2_followup_stats.py output.

Usage: python analysis/paper_v2_followup_figs.py paper_v2_fu_out
(reads runs.csv, tests.csv; writes fig3.pdf/png and tables.tex)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = sys.argv[1]
runs = pd.read_csv(os.path.join(OUT, "runs.csv"))
tests = pd.read_csv(os.path.join(OUT, "tests.csv"))

CELLS = ["1a_stem_right", "1b_stem_right", "2_stem_right", "2_stem_left", "2_dense_right_left", "3_right_left"]
CELL_LBL = ["1a/SR", "1b/SR", "2/SR", "2/SL", "2d/RL", "3/RL"]
NAME = {"drppo": "DRPPO", "hjb_aux": "Hard-HJB", "cbf_aux": "CBF", "soft_hjb_aux": "Soft-HJB",
        "eikonal_aux": "Eikonal", "fusion_aux": "Fusion", "rule_based": "TTC rule", "rule_based_row": "ROW rule"}
CRITIC, ACTOR = ["hjb_aux", "cbf_aux"], ["soft_hjb_aux", "eikonal_aux", "fusion_aux"]
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#8c8c8c", "#1f1f1f", "#6b6b6b"
MARK = {"hjb_aux": "o", "cbf_aux": "s", "soft_hjb_aux": "^", "eikonal_aux": "D", "fusion_aux": "v"}
COL = {m: BLUE for m in CRITIC} | {m: ORANGE for m in ACTOR}
main = runs[runs.src.isin(["v2", "A", "D"]) & ~runs.method.str.contains("nokl|tau")]

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 3.6), gridspec_kw={"height_ratios": [1.1, 1]})

# (a) success difference from DRPPO, greedy evaluation, main family
t = tests[(tests.family == "main") & (tests.metric == "success")]
methods = CRITIC + ACTOR
off = np.linspace(-0.28, 0.28, len(methods))
a.axhline(0, color=INK2, lw=0.6, zorder=0)
for i, m in enumerate(methods):
    for j, c in enumerate(CELLS):
        r = t[(t.comparison == f"{m} vs drppo") & (t.cell == c)].iloc[0]
        x = j + off[i]
        a.plot([x, x], [100 * r.diff_lo, 100 * r.diff_hi], color=COL[m], lw=1.0, zorder=2)
        a.plot(x, 100 * r["diff"], MARK[m], color=COL[m], ms=4.2, mec="white", mew=0.5, zorder=3,
               label=NAME[m] if j == 0 else None)
a.set_xticks(range(len(CELLS)), CELL_LBL)
a.set_xlim(-0.6, len(CELLS) - 0.4)
a.set_ylabel("Success vs. DRPPO (pp)")
a.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
a.set_axisbelow(True)
for s in ["top", "right"]:
    a.spines[s].set_visible(False)
a.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=0.8, fontsize=6.8)
a.text(0.0, 1.17, "(a)", transform=a.transAxes, fontweight="bold")

# (b) policy entropy, last 100k training steps, one point per run
groups = [("drppo", main, GREY, False), ("hjb_aux", main, BLUE, False), ("cbf_aux", main, BLUE, False),
          ("soft_hjb_aux", main, ORANGE, False), ("eikonal_aux", main, ORANGE, False),
          ("fusion_aux", main, ORANGE, False),
          ("soft_hjb_aux_tau01", runs, ORANGE, True), ("fusion_aux_tau01", runs, ORANGE, True),
          ("soft_hjb_aux_nokl", runs, ORANGE, True), ("eikonal_aux_nokl", runs, ORANGE, True)]
labels = ["DR-\nPPO", "Hard", "CBF", "Soft", "Eik.", "Fus.",
          "Soft\n$\\tau$ 0.1", "Fus.\n$\\tau$ 0.1", "Soft\nno\nKL", "Eik.\nno\nKL"]
rng = np.random.default_rng(0)
for k, (m, frame, col, hollow) in enumerate(groups):
    v = frame[frame.method == m]["policy_entropy"].dropna().values
    b.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=5, facecolor="white" if hollow else col,
              edgecolor=col, linewidth=0.5, alpha=0.9, zorder=2)
    b.plot([k - 0.3, k + 0.3], [v.mean(), v.mean()], color=INK, lw=1.2, zorder=3)
b.axvline(5.5, color="#cccccc", lw=0.6, ls=(0, (2, 2)))
b.set_xticks(range(len(groups)), labels, fontsize=5.4)
b.set_ylabel("Policy entropy (nats)")
b.set_ylim(0, 1.7)
b.axhline(np.log(5), color="#cccccc", lw=0.6)
b.text(9.45, np.log(5) + 0.03, "uniform (ln 5)", ha="right", va="bottom", fontsize=6, color=INK2)
b.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
b.set_axisbelow(True)
for s in ["top", "right"]:
    b.spines[s].set_visible(False)
b.text(0.0, 1.03, "(b)", transform=b.transAxes, fontweight="bold")
fig.tight_layout(h_pad=1.2)
fig.savefig(os.path.join(OUT, "fig3.pdf"))
fig.savefig(os.path.join(OUT, "fig3.png"), dpi=220)


# ---------------- tables ----------------
def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


L = []
for m in ["drppo", "hjb_aux", "cbf_aux", "soft_hjb_aux", "eikonal_aux", "fusion_aux", "rule_based", "rule_based_row"]:
    if m in ("soft_hjb_aux", "rule_based"):
        L.append(r"\midrule")
    ch = {"drppo": "--", "hjb_aux": "critic", "cbf_aux": "critic", "soft_hjb_aux": "critic+actor",
          "eikonal_aux": "actor", "fusion_aux": "critic+actor"}.get(m, "--")
    cells = []
    for c in CELLS:
        x = main[(main.method == m) & (main.cell == c)]
        cells.append(f"{100 * x.success.mean():.1f} / {x.time_to_pass.mean():.1f}")
    L.append(f"{ch} & {NAME[m]} & " + " & ".join(cells) + r" \\")
L.append("% ---- Table II rows")
CL = {"1a_stem_right": "1a/SR", "1b_stem_right": "1b/SR", "2_stem_right": "2/SR", "2_stem_left": "2/SL"}
for fam, comps in [("ablation", [("soft_hjb_aux KL off vs on", "Soft-HJB"), ("eikonal_aux KL off vs on", "Eikonal")]),
                   ("tau", [("soft_hjb_aux tau0.1 vs tau1", "Soft-HJB"), ("fusion_aux tau0.1 vs tau1", "Fusion")])]:
    L.append(r"\midrule")
    for c in (["1a_stem_right", "1b_stem_right", "2_stem_left"] if fam == "ablation" else
              ["1a_stem_right", "2_stem_right", "2_stem_left"]):
        for comp, nm in comps:
            def cv(metric, scale, nd):
                r = tests[(tests.family == fam) & (tests.metric == metric) & (tests.cell == c) &
                          (tests.comparison == comp)].iloc[0]
                return f"{scale * r.mean_y:.{nd}f} $\\to$ {scale * r.mean_x:.{nd}f} ({fmt_p(r.p_holm)})"
            L.append(f"{CL[c]} & {nm} & {cv('success', 100, 1)} & {cv('policy_entropy', 1, 2)} \\\\")
open(os.path.join(OUT, "tables.tex"), "w").write("\n".join(L) + "\n")
print("ok")
