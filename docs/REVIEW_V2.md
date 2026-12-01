# Review of the v1 code for further defects (Phase 2)

Draft, started during the Phase 1 walkthrough. Findings beyond Section 7 of `docs/HANDOFF_VERA.md`. Line numbers refer to `4a14919`. Nothing here is fixed without Vera's go-ahead; the fix list is frozen at the end of Day 3.

Severity scale as in the handoff: Critical, High, Medium, Low.

| ID | Severity | Where | Finding | Status |
|---|---|---|---|---|
| N1 | Medium | `env/sumo_env.py:424–430, 452–458`; `scenario/generator.py:149–152` | `jm_ignore` never applied: the `*_pXX` vehicle types are never defined | confirmed by reading; probe pending |
| N2 | Low–Medium | `scenario/behavior_sampler.py:450, 528, 564` | `ego_approach_speed` overwritten by the pedestrian block, mistiming motorcycles in bar-origin cells | confirmed by reading |
| N4 | Low | `env/sumo_env.py:852–858, 930`; `scenario/generator.py:78–…` | χ ("crosses the junction") is constant 1.0 for every agent | confirmed by reading |
| N3 | Low | `env/sumo_env.py:359–362` | Pedestrian scenarios regenerate `t.net.xml` on reset, dirtying tracked files (header only; geometry identical under 1.26.0) | observed |

Note: a finding first logged here as N5 (logged `mean_reward`) is already B24 in the handoff and was removed.

## N1. `jm_ignore` never applied (Medium)

- **What is wrong.** `_spawn_actors` chooses `CarOther_<pXX>` or `Motorcycle_<pXX>` only if that type exists in SUMO (`traci.vehicletype.getIDList()`). The generator writes only `Car`, `CarOther` and `Motorcycle` to `t.rou.xml`, and no code defines the `_pXX` types (repository-wide grep, excluding `results/`). The insurance and third vehicles use `CarOther`/`Motorcycle` directly. Nothing calls a setter for `jmIgnoreFoeProb` either.
- **Effect.** No vehicle ever ignores right of way. The `rule_violating`, `aggressive`, `erratic`, `drunk` and `late_brake` styles lose their `jm` component, and the `--jm_ignore_fixed` option (robustness tier) is a no-op. Any paper text describing rule-violating agents would be inaccurate.
- **Evidence to add.** A probe that spawns a `rule_violating` car and prints `traci.vehicle.getTypeID` and `traci.vehicletype.getParameter(type, "junctionModel.jmIgnoreFoeProb")`.
- **Proposed fix.** Either write the five `_pXX` vTypes (with `jmIgnoreFoeProb`) in the generator, or set the parameter per vehicle after adding it (`traci.vehicle.setParameter(vid, "junctionModel.jmIgnoreFoeProb", str(p))`). Or document that agents always respect priority. Decision for Vera; it changes the scenario distribution, so record it in `CHANGES_V2.md`.
- **Test.** After spawning, the vehicle's effective `jmIgnoreFoeProb` equals the sampled value.

## N2. `ego_approach_speed` overwritten (Low–Medium)

- **What is wrong.** `sample()` sets `ego_approach_speed` to 6.0 (stem) or 10.0 (bar) at 341/344. The pedestrian block reassigns it to 6.0 at 450 for its own timing, and the motorcycle block (528, 564) then reads the overwritten value.
- **Effect.** In bar-origin cells with both pedestrians and motorcycles (scenarios 3 and 4; core cell 3/right_left), motorcycles are timed for a slower ego than intended, so they tend to arrive later than designed. Stem-origin cells are unaffected (both values are 6.0).
- **Proposed fix.** Use a local name in the pedestrian block. This changes the scenario distribution for those cells; record it.
- **Test.** With a fixed RNG, the motorcycle's `depart_time`/`depart_pos` for `right_left` are identical with and without `has_ped`.

## N3. Network files regenerated on reset (Low)

- **What is wrong.** `_start_sumo` regenerates the scenario when a pedestrian scenario's config is judged static (359–362), which rewrites the tracked `t.net.xml`.
- **Effect.** Only header metadata changed under netconvert 1.26.0 (version, date, absolute paths); the network itself is identical. It creates noise in `git status`, and a different netconvert version could silently change geometry.
- **Proposed fix.** Generate into an untracked build directory, or restore the files before commits; decide with Vera. Not a priority.

## N4. χ is constant (Low)

- **What is wrong.** For vehicles, χ = 1 if the route contains an `_in` and an `_out` edge (`sumo_env.py:852–858`); every route in `ALL_VEHICLE_ROUTES` does. Pedestrians are hard-coded to 1.0 (930).
- **Effect.** One constant input per agent slot, and one constant ξ coordinate if χ enters ξ (check in Block 7). Harmless for learning, but the paper must not describe χ as informative.
- **Proposed fix.** Either define it meaningfully (e.g. "the agent's path crosses the ego's path"), or leave it and document it as constant. Not a priority.


## Deferred: look into after the brief's fixes (Vera, 1 Dec)

### D-RB1. Rule-based reference cannot anticipate merges

- **Observed** (B12 spot check, 2/stem_right, 20 episodes): all 3 contacts are merges. The ego turns right into the bar at ~11 m/s while a through car at ~13.8 m/s approaches; straight-line TTC stays at the 10 s cap during the turn and drops to ~0.3 s one step before contact.
- **Cause.** The TTC gate extrapolates both agents in straight lines and never yields by right of way.
- **Options to evaluate.** (1) Use the far-zone/near-zone split the v1 docstring describes: within a few metres of the conflict zone, CREEP unless no priority agent is approaching. (2) Gate on τ/Δτ (who reaches the conflict zone first) as well as TTC. (3) Leave the rule as is and describe the limitation.
- **Constraint.** The rule-based policy is a reference baseline; any change must be decided before the main grid runs and described exactly in the paper.
