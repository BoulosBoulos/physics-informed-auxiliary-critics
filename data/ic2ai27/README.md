# Data behind the IC2AI 2027 paper

"Critic or Actor? Where a Physics Prior Should Enter a Discrete-Action
Reinforcement Learning Agent at an Unsignalized Intersection"

This folder holds the per-run results that every number, table and figure in
the paper is computed from, so the statistics can be rerun without SUMO, a GPU
or any training. The unit of analysis is the training run.

## Contents

| Folder or file | What it holds |
|---|---|
| `results_v2/tier1/` | C1 runs (first five seeds) and the two reference rules, greedy evaluation |
| `results_v2/c2_actor_kl/` | C2 ablation runs (actor KL term off) |
| `results_v2_fu/` | Follow-up runs: repeated Eikonal runs after the unit fix, the five extra seeds, the 1a/stem_right ablation, and C4 (tau = 0.1) |
| `results_v2_stochastic/`, `results_v2_fu_stochastic/` | The same runs evaluated once more with sampled actions (exploratory) |
| `c3_surrogate_error.txt` | C3: surrogate 1 s position error by road-user type, and the TTC response check |
| `analysis_output/` | Output of the scripts below: `runs.csv` (one row per run), `tests.csv` (every comparison with p, Holm p and Cohen's d), `summary.csv`, `tables.tex` |

Each run folder keeps only the files the analysis reads:
`eval_metrics.csv` (one row per evaluation episode, 300 per run),
`metrics.csv` (training log, used for policy entropy and training success over
the last 100k steps), `meta.json`, and for Eikonal the
`train_eikonal_aux_*.csv` log. Raw simulator logs and checkpoints are not
included.

Runs under `results_v2/tier1/*eikonal_aux*` were trained before the Eikonal
unit fix (paper, Section 5). The analysis labels them `v2_bug` and does not use
them in any reported comparison; the repeated runs in `results_v2_fu/` replace
them.

## Reproduce the paper's numbers

From the repository root:

```bash
pip install pandas numpy scipy matplotlib
python analysis/paper_v2_followup_stats.py data/ic2ai27/results_v2 data/ic2ai27/results_v2_stochastic data/ic2ai27/results_v2_fu data/ic2ai27/results_v2_fu_stochastic paper_out
python analysis/paper_v2_followup_figs.py paper_out
```

The first script writes `runs.csv`, `tests.csv` and `summary.csv`, identical
to those in `analysis_output/`. The second writes Fig. 2 (`fig3.pdf`) and
Tables 1 and 2 (`tables.tex`).

Holm families, per metric (`family` column in `tests.csv`):

| Family | Comparisons | Paper |
|---|---|---|
| `main` | 5 physics methods vs DRPPO x 6 cells = 30 | Table 1, Sections 6.1 and 6.2 |
| `repl` | the extra seeds alone, 5 methods x 3 cells = 15 | Section 6.2 ("all 9 when the extra seeds are analyzed alone") |
| `ablation` | actor KL off vs on, 2 methods x 3 cells = 6 | Table 2 (C2) |
| `tau` | tau = 0.1 vs 1 and vs DRPPO, 2 methods x 3 cells x 2 = 12 | Table 2 (C4) |

C3 is produced by `python tools/validation/fa_error.py 4242 20`, which needs
SUMO.
