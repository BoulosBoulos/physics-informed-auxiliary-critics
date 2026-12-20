# v2 follow-up: plan and predictions

Written 10 Dec 2026, after the v2 results and a code review, and committed
before any follow-up run. The grids are defined in `config_followup_v2.yaml`
and run with `experiments/pde/run_v2_grid.py --grid fu_a fu_b fu_c fu_d`.
Everything not listed there is the v2 configuration (`config_frozen_v2.yaml`).

## Why

The code review of 10 Dec found:

1. **E5, a unit error in the Eikonal slowness.** T is counted in macro-steps
   (0.1 s), the positions in ξ in metres, but the slowness was c = 1/v_eff in
   s/m. In steps per metre it is 1/(v_eff·Δt), 10× larger. Fixed in
   `models/pde/residuals.py` (`docs/CHANGES_V2.md`, E5).
2. **The physics targets of the actor channel are close to uniform at τ = 1.**
   π_soft and π_eik compare the actions over one 0.1 s step, where the action
   values differ by about 0.01–0.5. Not a bug. A KL term toward a near-uniform
   target acts as an extra entropy bonus, which matches the entropy rise of the
   actor-coupled methods in C1 and its removal in C2.
3. **Power.** With n = 5 runs per cell, only effects of d ≈ 2 or larger can be
   detected.

### Test runs for E5 (1b/stem_right, seed 42, before the follow-up)

Before rerunning Eikonal, single test runs were made in a Linux sandbox (CPU
PyTorch 2.15, SUMO 1.26, one thread each). T at success-terminal states should
be near 0 and T on collision states near T_max = 600.

| Version | Last logged step | T at success | T at collision | ALM λ |
|---|---|---|---|---|
| v2 code (as in the grid) | 127k | 268 | 281 | 6.7·10³ |
| v2 grid run, same cell and seed (server) | 373k | 333 | 332 | 1.5·10⁴ |
| E5 (units only) | 127k | 19 | 12 | 3.2·10⁷ |
| E5 + signed multiplier | 127k | 34 | 24 | 7.8·10² |
| E5 + signed multiplier, μ fixed at 1 | 168k | 162 | 157 | −0.3 |
| No Eikonal term (anchors and grounding only) | 168k | 0 | 600 | – |

The critic separates success from collision states once the Eikonal term is
removed, and none of the Eikonal variants does. The anchors set T = 600 on
every state of an episode that ends in a collision, including early states that
look like those of successful episodes, while the Eikonal equation lets T
change only at the rate c per metre; the constraint therefore pulls T toward a
flat compromise. The unit fix is kept because it is correct; the multiplier
variants were not adopted. Decision (Vera, 10 Dec): rerun Eikonal on the
corrected code (A) and explain its critic as uninformative, with the
no-Eikonal-term control as evidence.

## Experiments

| | Grid | Runs | What |
|---|---|---|---|
| A | `fu_a` | 40 | Eikonal on the E5 code: all six C1 cells and the two C2 cells (KL off), v2 seeds. Replaces the v2 Eikonal runs in every table. |
| B | `fu_b` | 30 | Soft-HJB and Fusion with τ_soft = 0.1 (v2: 1.0) in 1a/stem_right, 2/stem_right, 2/stem_left, v2 seeds. |
| C | `fu_c` | 10 | Actor-KL ablation in 1a/stem_right: Soft-HJB `--lambda_actor_kl 0`, Eikonal `--beta_KL 0`, v2 seeds. |
| D | `fu_d` | 90 + 30 rule evaluations | Five more seeds (111, 222, 333, 444, 555) for all six methods and both rules in 1a/stem_right, 2/stem_right, 2/stem_left. |

Every learned run gets the deterministic evaluation (primary, as in v2) and the
stochastic follow-up evaluation (`results_v2_fu_stochastic/`), 3 seeds × 100
episodes each.

## Analysis plan

Unit of analysis: the run. Metrics: deterministic success (primary), policy
entropy over the last 100k training steps (mechanism), stochastic success
(secondary), and for Eikonal the final T at success and collision states.
Tests: Welch t-test, Holm within each family, Cohen's d, as in v2.

- Main comparison: as in v2 (5 methods vs DRPPO × 6 cells = 30 comparisons per
  metric, Holm), with Eikonal from A and with 10 runs per method in the three
  D cells (v2 seeds + D seeds). Results for the v2 seeds and for the D seeds
  alone are also reported, as a replication check.
- Ablation family: KL on vs off for Soft-HJB and Eikonal in 1a/stem_right,
  1b/stem_right and 2/stem_left (6 comparisons per metric, Holm). KL-on runs:
  v2 (Soft-HJB) and A (Eikonal), v2 seeds.
- Temperature family: τ = 0.1 vs τ = 1 and τ = 0.1 vs DRPPO, for Soft-HJB and
  Fusion in the three B cells (12 comparisons per metric, Holm), v2 seeds.

All runs are reported. A run is rerun only after an infrastructure failure
(it did not finish), from scratch, with the same seed. No setting is changed
after the follow-up runs start.

## Predictions (stated before the runs)

A, Eikonal on the corrected code:
- A1. The critic stays uninformative: in a majority of runs in every cell,
  T at collision states exceeds T at success states by less than 60 steps
  (10 % of T_max).
- A2. Its entropy stays above DRPPO's in at least 4 of the 6 cells (actor
  channel with a near-uniform target).
- A3. No significant success difference from DRPPO after Holm.

B, an informative target (τ = 0.1):
- B1. Entropy at τ = 0.1 is significantly lower than at τ = 1 in all six
  comparisons (2 methods × 3 cells).
- B2. Entropy at τ = 0.1 is not significantly above DRPPO's in any of the six
  comparisons.
- B3. In 1a/stem_right, mean deterministic success at τ = 0.1 is higher than at
  τ = 1 for both methods (direction only; no significance predicted).
- If B1 fails, the near-uniform-target explanation of the entropy rise is not
  supported, and the paper says so.

C, ablation in 1a/stem_right:
- C1. Switching the actor KL off lowers entropy for Soft-HJB and Eikonal, as in
  the C2 cells (significant after Holm in the ablation family).
- C2. Mean deterministic success with the KL off is at least that with it on,
  for Soft-HJB (direction only).

D, five more seeds:
- D1. In the D seeds alone, the entropy of each actor-coupled method (Soft-HJB,
  Fusion, Eikonal) is above DRPPO's in each of the three cells (9 of 9
  directions).
- D2. No success or collision difference from DRPPO is significant after Holm
  with 10 runs per cell.

## Outcome (added 19 Dec 2026, after the runs)

All 200 follow-up jobs finished (15.4 h, no failures); every evaluation has 300
episodes. Statistics: `analysis/paper_v2_followup_stats.py`, figure and tables:
`analysis/paper_v2_followup_figs.py`. The script reproduces every v2 number of
the paper exactly.

| Prediction | Result |
|---|---|
| A1 Eikonal critic stays uninformative | Held: T at collision − T at success < 60 steps in 30/30 C1 runs (and 15/15 D runs); median 7 vs. 4 steps; ALM λ 1.7·10⁷–2.4·10⁸ |
| A2 Eikonal entropy above DRPPO in ≥ 4/6 cells | Held: 6/6, all significant after Holm |
| A3 no significant success difference | Held (largest: 2/stem_right, −9.3 pp, Holm p = 0.28) |
| B1 τ = 0.1 entropy significantly below τ = 1 in 6/6 | Held (Holm p ≤ 0.023) |
| B2 τ = 0.1 entropy not significantly above DRPPO | Held (Holm p ≥ 0.07) |
| B3 1a success at τ = 0.1 > τ = 1 for both | Held (Soft-HJB +0.9, Fusion +4.0 pp; not significant) |
| C1 KL off lowers entropy in 1a for both | Held (Holm p ≤ 0.002) |
| C2 1a Soft-HJB success KL off ≥ on | Held (95.3 vs. 93.0 %) |
| D1 entropy above DRPPO in the D seeds, 9/9 | Held (9/9, all significant) |
| D2 no significant success/collision difference with n = 10 | Held |
