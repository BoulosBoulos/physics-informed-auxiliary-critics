"""Fig. 3 and LaTeX tables for the v2 paper, from paper_stats.py output.

Usage (after paper_v2_stats.py): python analysis/paper_v2_figs.py paper_v2_out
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

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})

fig, (a, b) = plt.subplots(2, 1, figsize=(3.45, 4.1), gridspec_kw={"height_ratios": [1.15, 1]})

# (a) success difference from DRPPO, deterministic evaluation
t = tests[(tests.family == "C1") & (tests.metric == "success")]
methods = CRITIC + ACTOR
off = np.linspace(-0.28, 0.28, len(methods))
a.axhline(0, color=INK2, lw=0.6, zorder=0)
for i, m in enumerate(methods):
    for j, c in enumerate(CELLS):
        r = t[(t.method == m) & (t.cell == c)].iloc[0]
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

# (b) policy entropy, last 100k training steps, all runs
groups = [("drppo", "C1", GREY), ("hjb_aux", "C1", BLUE), ("cbf_aux", "C1", BLUE),
          ("soft_hjb_aux", "C1", ORANGE), ("eikonal_aux", "C1", ORANGE), ("fusion_aux", "C1", ORANGE),
          ("soft_hjb_aux_nokl", "C2", ORANGE), ("eikonal_aux_nokl", "C2", ORANGE)]
labels = ["DRPPO", "Hard-\nHJB", "CBF", "Soft-\nHJB", "Eik.", "Fusion", "Soft-\nHJB\nno KL", "Eik.\nno KL"]
rng = np.random.default_rng(0)
for k, (m, exp, col) in enumerate(groups):
    v = runs[(runs.method == m) & (runs.exp == exp)]["policy_entropy"].dropna().values
    hollow = m.endswith("_nokl")
    b.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=7, facecolor="white" if hollow else col,
              edgecolor=col, linewidth=0.6, alpha=0.9, zorder=2)
    b.plot([k - 0.3, k + 0.3], [v.mean(), v.mean()], color=INK, lw=1.2, zorder=3)
b.axvline(5.5, color="#cccccc", lw=0.6, ls=(0, (2, 2)))
b.set_xticks(range(len(groups)), labels, fontsize=6.3)
b.set_ylabel("Policy entropy (nats)")
b.set_ylim(0, 1.65)
b.axhline(np.log(5), color="#cccccc", lw=0.6)
b.text(7.45, np.log(5) + 0.03, "uniform (ln 5)", ha="right", va="bottom", fontsize=6, color=INK2)
b.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
b.set_axisbelow(True)
for s in ["top", "right"]:
    b.spines[s].set_visible(False)
b.text(0.0, 1.03, "(b)", transform=b.transAxes, fontweight="bold")

fig.tight_layout(h_pad=1.2)
fig.savefig(os.path.join(OUT, "fig3.pdf"))
fig.savefig(os.path.join(OUT, "fig3.png"), dpi=220)

# ---------------- tables ----------------
c1 = runs[runs.exp == "C1"]
tc1 = tests[tests.family == "C1"]
lines = []
lines.append(r"\begin{table*}[t]")
lines.append(r"\centering")
lines.append(r"\caption{Main comparison (C1): success rate (\%) and mean time to pass of successful episodes (s), deterministic evaluation, mean over 5 runs $\times$ 300 episodes. Collision rate $= 100 -$ success (timeouts $\le 0.2$\,\%). No physics method differs significantly from DRPPO in any cell (Welch, Holm over 30 comparisons per metric, $\alpha = 0.05$). Rules are references and are not tested.}")
lines.append(r"\label{tab:main}")
lines.append(r"\small")
lines.append(r"\begin{tabular}{llcccccc}")
lines.append(r"\toprule")
lines.append(r"Channel & Method & 1a/stem\_right & 1b/stem\_right & 2/stem\_right & 2/stem\_left & 2\_dense/right\_left & 3/right\_left \\")
lines.append(r"\midrule")
order = [("none", "drppo"), ("critic", "hjb_aux"), ("critic", "cbf_aux"), ("actor", "soft_hjb_aux"),
         ("actor", "eikonal_aux"), ("both", "fusion_aux"), ("rule", "rule_based"), ("rule", "rule_based_row")]
chan = {"none": "--", "critic": "critic", "actor": "critic+actor", "both": "critic+actor", "rule": "reference"}
chan["actor"] = "actor"
for g, m in order:
    if m == "soft_hjb_aux":
        lines.append(r"\midrule")
    if m == "rule_based":
        lines.append(r"\midrule")
    ch = {"drppo": "--", "hjb_aux": "critic", "cbf_aux": "critic", "soft_hjb_aux": "critic+actor",
          "eikonal_aux": "actor", "fusion_aux": "critic+actor", "rule_based": "--", "rule_based_row": "--"}[m]
    cells = []
    for c in CELLS:
        x = c1[(c1.method == m) & (c1.cell == c)]
        cells.append(f"{100 * x.success.mean():.1f} / {x.time_to_pass.mean():.1f}")
    lines.append(f"{ch} & {NAME[m]} & " + " & ".join(cells) + r" \\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table*}")

# Table III: C2
c2 = runs[runs.exp == "C2"]
tc2 = tests[tests.family == "C2"]
lines.append("")
lines.append(r"\begin{table}[t]")
lines.append(r"\centering")
lines.append(r"\caption{Actor-channel ablation (C2): actor KL term on (C1 runs) vs.\ off, mean over 5 runs; $p$: Welch, Holm over the 4 comparisons per metric. Success: deterministic evaluation; entropy and training success: last 100k training steps (stochastic policy).}")
lines.append(r"\label{tab:ablation}")
lines.append(r"\small")
lines.append(r"\setlength{\tabcolsep}{3pt}")
lines.append(r"\begin{tabular}{llccc}")
lines.append(r"\toprule")
lines.append(r"Cell & Method & Success (\%) & Entropy (nats) & Train succ.\ (\%) \\")
lines.append(r" & & on $\to$ off ($p$) & on $\to$ off ($p$) & on $\to$ off ($p$) \\")
lines.append(r"\midrule")


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


for c, cl in [("1b_stem_right", "1b/SR"), ("2_stem_left", "2/SL")]:
    for m in ["soft_hjb_aux", "eikonal_aux"]:
        def cellv(metric, scale, nd):
            r = tc2[(tc2.cell == c) & (tc2.method == m) & (tc2.metric == metric)].iloc[0]
            return f"{scale * r.drppo:.{nd}f} $\\to$ {scale * r['mean']:.{nd}f} ({fmt_p(r.p_holm)})"
        lines.append(f"{cl} & {NAME[m]} & {cellv('success', 100, 1)} & {cellv('policy_entropy', 1, 2)} & {cellv('train_success', 100, 1)} \\\\")
lines.append(r"\bottomrule")
lines.append(r"\end{tabular}")
lines.append(r"\end{table}")
open(os.path.join(OUT, "tables.tex"), "w").write("\n".join(lines) + "\n")
print("ok")
