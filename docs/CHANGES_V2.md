# Changes from v1 to v2

Every change that can affect results, in commit order. IDs refer to `docs/HANDOFF_VERA.md` (B, D, E) and `docs/REVIEW_V2.md` (N). Results in `results_v2/` are not comparable with v1 results.

| ID | Change | Affects | Test |
|---|---|---|---|
| B27 | Pin `eclipse-sumo==1.26.0` and `traci==1.26.0` in `requirements.txt` | reproducibility | (environment) |
| B1 | SUMO angles converted with `ψ = wrap(π/2 − radians(angle))` via `state.builder.sumo_angle_to_psi`, at the ego, vehicle and pedestrian sites in `env/sumo_env.py`. All consumers already used the math convention, so this corrects relative positions and velocities in the ego frame, CPA/TTC (observation, risk reward, rule-based gate, ξ), e_ψ, the sign of ψ̇ and κ, and the intent-history features. | observation, reward, ξ, rule-based policy | `tests/test_b1_heading.py` |
| B10 | `SumoEnv(seed=...)` seeds the environment RNG and the behavior sampler once; every `reset()` draws a SUMO `--seed` from the environment RNG (recorded as `info["sumo_seed"]`). All six `train_*.py` build the training environment with `seed=args.seed`; `train_eikonal_aux.py` also seeds Python's `random` (replay sampling). `meta.json` gains a `seeding` field. Unseeded resets continue the seeded stream; evaluation episodes, which reset with explicit seeds, are now also reproducible in SUMO's noise. | reproducibility; SUMO driver noise now varies across episodes (v1: same SUMO default seed in every episode) | `tests/test_b10_seeding.py` |
| B3 | TTC redefined as the time until the relative position first enters the 2 m safety radius (0 if already inside, capped at 10 s if it never enters or the pair is not closing). One helper, `state/ttc.py` (`ttc_np`, `ttc_torch`), now used by the observation (`state/builder.py`), `ttc_min` (`env/sumo_env.py`: risk reward and ξ[7]), the surrogate (`models/pde/dynamics.py`) and collocation (`models/pde/collocation.py`). t_cpa and d_cpa are unchanged. The risk term (TTC < 3 s) and the rule-based gate now test a real time to collision; in v1 TTC was 0 for any agent on a collision course however far away, so the risk penalty fired at long range. TTC is also bounded to [0, 10] s (part of B9). | observation, reward, ξ, surrogate, rule-based policy | `tests/test_b3_ttc.py` |

## Notes for the regression probes

- `tools/handoff/probes/probe_env.py:93–96` recomputes the old and the corrected heading from SUMO's raw angle; it does not read the environment's ψ, so its `heading_cos_code` stays ≈ 0 after B1. Patch it to read `info["raw_obs"]` before the final regression run. After B1, the environment's ψ gives a mean displacement cosine above 0.98 (`test_heading_matches_displacement`).
