# Probes (26 November 2026)

These two scripts produced the "probe" measurements quoted in Section 7 of `HANDOFF_VERA.md`. They run against the repository's own code, using its rule-based policy and SUMO 1.26.0.

## Setup

```bash
export SUMO_HOME="$(python -c 'import sumo; print(sumo.SUMO_HOME)')"
export PATH="$SUMO_HOME/bin:$PATH"
```

## Usage

```bash
python -I probe_env.py       <repo_dir> <scenario/maneuver> <n_episodes>   # e.g. 1b/stem_right 6
python -I probe_surrogate.py <repo_dir> <scenario/maneuver> <n_episodes>   # e.g. 2_dense/right_left 5
```

- Both scripts load `models/rule_based_policy.py` directly from its file path, to avoid the torch import in `models/__init__.py`.
- `probe_surrogate.py` contains a line-by-line numpy transcription of `models/pde/dynamics.py::BehavioralDynamics.one_step`. If you change `one_step`, update the transcription, or replace it with a call to the real torch code.
- Episode seeds: `probe_env.py` uses 5000 + k; `probe_surrogate.py` uses 6000 + k.

## What the outputs mean, before vs after the fixes

### probe_env.py

| Key | Before the fixes (`results_2026-11-26/`) | Expected after |
|---|---|---|
| `heading_cos_code` / `heading_cos_fixed` | 0.006 / 0.991 (1b), −0.026 / 0.992 (4) | code value > 0.98 (B1) |
| `ped_in_crosswalk_code` / `ped_near_center_code` | 0 of all pedestrian-steps | > 0, close to the junction-relative counts (B4) |
| `veh_pi_row_when_ego_on_stem_and_agent_on_bar` | 1,309 samples, all 0.2 | > 0.5 (B5) |
| `pothole_center` / `pothole_min_dist_ego_to_box_center` | x ≈ 0, y < 0 (off the map); ≥ 17.7 m | on the ego lane; reached (B6) |
| `obs_absmax_by_index` | τ, Δτ ≈ 8.8e7; TTC ≈ 6e6 | within the documented caps (B9) |
| `steps_with_feature_gt_1e6` | 120 / 1,374 (1b), 950 / 2,602 (4) | 0 (B9) |
| `proximity_collisions` vs `sumo_collisions` | 5 vs 0 (1b) | after B2, terminal collisions are contact or SUMO-reported |

The proximity check in this script reads `info["proximity_collision"]`. After B2 changes `info`, adapt it.

### probe_surrogate.py

| Key | Before the fixes | Expected after |
|---|---|---|
| `ttc_min_identical_across_actions_frac` | 1.0 in all four cells | < 1 in conflict states (B14) |
| `padded_slot_TTC_increment_one_step` | −48.75 in every empty slot | 0 (B15) |
| `stopped_ego_delta_tau_GO_minus_STOP` | median 1.0e7–2.6e7 | bounded by the Δτ cap (B9, B16) |
| `largest_GO_increment_coords` | ξ indices 22/44/66 (Δτ), ~3e7 | no coordinate dominated by ε-divisions |
| `row.row_fire_veh` / `row.row_fire_ped` | 0 / 0 over 6,231 steps | > 0 in conflict episodes (B4, B5) |
| `top5.steps_dropped_approaching_while_exited_kept` | 208 of 476 (2_dense), 143 of 339 (4) | 0 (B8) |
