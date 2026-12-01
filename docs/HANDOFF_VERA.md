# Handoff: fix the simulator defects and rerun the core experiments

**Project.** Physics-informed auxiliary critics for behavioral decision-making of an autonomous vehicle at an unstructured T-intersection (SUMO, recurrent PPO, five discrete commands).
**Repository.** https://github.com/BoulosBoulos/physics-informed-auxiliary-critics (public; `main` at `4a14919`).
**Prepared.** 26 November 2026, from Boulos's work, for Vera and for the Claude Code session working with her.
**Companion bundle.** `vera_handoff_bundle.zip`: this file, the probe scripts that produced the measurements quoted below, their outputs, and the earlier validation scripts.

---

## 0. How to use this file

**Vera**
1. Do Phase 0 (Section 4): clone the repository and install the pinned simulator.
2. Copy this file to `docs/HANDOFF_VERA.md` and unzip the bundle into `tools/handoff/` (create it).
3. Open Claude Code at the repository root. First message: *"Read docs/HANDOFF_VERA.md completely. Then do Phase 0 checks and Phase 1, and explain everything to me as you go."*
4. Section 13 is your calendar. Section 14 says what to cut if you fall behind.

**Claude**
This file is your brief. It gives you (a) the project and its current state, (b) the rules for working in this repository, (c) every defect found so far, with file, line, evidence, fix and test, (d) how to review the rest of the code for further defects, and (e) what to run before the deadline and what not to run.
- Line numbers refer to commit `4a14919`. All Python, YAML and shell code there is identical to the earlier frozen commit `68aaf06`; only documentation changed in between.
- Where this file and the code disagree, the code is the ground truth. Verify, then tell Vera.
- The measured numbers come from two sources: the earlier audit of the frozen code ("audit"), and probe runs on 26 November with the bundle's scripts ("probe"). All runs used eclipse-sumo 1.26.0 and the repository's rule-based policy, unless stated otherwise.

---

## 1. Where the project stands

- **Old runs.** The full experimental program was run on a cluster with the code at `68aaf06`: 12 scenario-maneuver cells × 7 methods × 10 seeds, with and without the intent encoder, plus sensitivity, robustness and held-out tiers. Outputs are in `results/`, and the tables in `results/tables/`.
- **Audit.** An audit then found defects in the simulator wrapper, the observation, the surrogate dynamics, one method's training loop and the analysis (Section 7).
  - Every method shares the environment defects, so method-to-method comparisons were internally consistent.
  - The absolute behavior, the physics prior and parts of the interpretation are not trustworthy.
- **Your task.** Fix the defects, prove each fix with a test, rerun a reduced core grid on the fixed code, and regenerate the results.
- **Nothing fixed yet.** `main` is the defective code plus documentation.

---

## 2. Deadline and definition of done

**The target is IC2AI'27 (ic2ai.org).**
- **Date.** The submission page lists **10 December 2026**, extended from 20 November, with no time zone stated.
- **Format.**
  - 4–6 pages including references.
  - IEEE two-column conference template.
  - Submitted through EDAS.
- **Anonymity.** The page says single-blind review, yet asks authors to remove names and affiliations. Check the call for papers. If anonymity is required, keep the GitHub URL out of the PDF, because it contains a name.
- **Plan.** Submit on 9 December and keep 10 December as buffer.

**Done means:**
1. Every in-scope Critical or High defect in Section 7 is fixed and covered by a test.
2. The core grid in Section 11 has run on the fixed code.
3. Every number, table and figure in the paper is regenerated from `results_v2/` by a script in the repository.

---

## 3. Rules for the Claude session

1. **Explain before you change.** For each defect:
   - show Vera the code, the evidence, the proposed change and the test;
   - implement only after she agrees;
   - make sure she can explain the fix in her own words.
2. **Branch.** Work on `v2-fixes`, created from `main`.
   - One commit per defect. The message starts with the defect ID, e.g. `B1: convert SUMO heading to the math convention`.
   - The test goes in the same commit.
   - Never push to `main`, never force-push, never rewrite history. The old commits are the provenance of the old results.
3. **Old results stay untouched.** Do not modify or delete anything under `results/`. New runs go to `results_v2/`.
4. **Configuration.** `config_frozen_v1.yaml` states that any change requires a v2.
   - Copy it to `config_frozen_v2.yaml` and make changes there.
   - Point `CONFIG_FILE` (`config_loader.py:34`) at the new file.
   - Regenerate the lock with `config_loader.generate_config_lock()` (`config_loader.py:181`).
   - Never edit v1.
5. **No silent changes.** Any change to hyperparameters, reward weights, seeds, evaluation protocol or metric definitions goes into `docs/CHANGES_V2.md`, with the reason.
6. **Pin the simulator** to eclipse-sumo 1.26.0. Results differ between SUMO 1.18 and 1.23+ (B27).
7. **Tests** go in `tests/`, which is currently empty. Use pytest, and mark tests that need SUMO so they can be skipped.
8. **Scope decisions are Vera's.** These include which cells to run, how many seeds, and what to drop. Present the options with their cost, then ask.
9. **Time-box.** If a single fix takes more than half a day, stop and tell Vera. Section 14 lists what can be cut.
10. **Traceability.** Every number that will appear in the paper must trace to a CSV in `results_v2/` produced by a script in the repository.

---

## 4. Phase 0: setup (about one hour)

```bash
# Partial clone: skips the ~4 GB of old checkpoints and per-episode logs (no Git LFS is used)
git clone --filter=blob:limit=2m --no-checkout \
    https://github.com/BoulosBoulos/physics-informed-auxiliary-critics
cd physics-informed-auxiliary-critics
git sparse-checkout init --no-cone
printf '/*\n!/results/\n/results/tables/\n' > .git/info/sparse-checkout
git checkout main
git switch -c v2-fixes

python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu      # CPU build (see "Run on CPU" below)
pip install "eclipse-sumo==1.26.0" "traci==1.26.0" numpy pyyaml gymnasium pandas scipy matplotlib pytest
export SUMO_HOME="$(python -c 'import sumo; print(sumo.SUMO_HOME)')"
export PATH="$SUMO_HOME/bin:$PATH"
sumo --version          # must print: Eclipse SUMO sumo 1.26.0
```

- **Scenario files.** `scenarios/sumo_*/` contain the networks but no `t.sumocfg` or route files. `SumoEnv` generates them on the first reset (`scenario/generator.py`), which needs `netconvert` on PATH.
- **torch is always needed.** `models/__init__.py` imports torch, so any script that imports `models.*` needs it, even if it only uses the environment.
- **Run on CPU.**
  - The block above installs the CPU build of torch, which avoids a multi-gigabyte CUDA download.
  - If you work on a GPU machine with CUDA torch installed, set `CUDA_VISIBLE_DEVICES=""`: the training scripts pick CUDA automatically whenever it is visible.
  - Batches are tiny and the simulator dominates. Earlier single-GPU runs took about 13 h each; the measured CPU time is 1–2 h on 2 threads. Many parallel CPU runs are the fast path.
- **Unused packages.** `requirements.txt` lists stable-baselines3, sb3-contrib, optuna, streamlit and plotly, which the current code does not use. Do not install them.
- **Partial-clone caveat.** Commands that need old blob contents or sizes, such as `git ls-tree -l` or `git log -p` on `results/`, trigger on-demand downloads of large files. To get specific old logs or checkpoints, add their paths to `.git/info/sparse-checkout` and run `git checkout`.

---

## 5. Phase 1: read the whole repository and explain it to Vera (Day 1)

**How to explain**
- Ask Vera what she already knows first: RL, PPO and GAE, POMDPs, recurrent policies, PDEs and physics-informed networks, SUMO/TraCI, PyTorch. Adapt the depth.
- Go top-down:
  1. what the ego does;
  2. how one episode and one step run;
  3. what the policy observes;
  4. how PPO learns;
  5. what the auxiliary critics add;
  6. how a run is evaluated, and how two methods are compared statistically.
- For each core file, cover its role, inputs and outputs, units and coordinate frames, key equations, and the files it connects to. Cite line numbers.
- After each block, ask Vera two or three questions that check understanding.
- Write the explanation into `docs/CODEBASE_GUIDE.md` as you go, so she keeps it.
- Read every core file in full. For every other file, read enough to classify it as core, support, legacy or verification artifact, and record the class in the guide.

**Reading order (core)**
1. `config_frozen_v1.yaml`, `config_loader.py`: every hyperparameter, and how the scripts read them.
2. `scenario/generator.py` and `scenarios/sumo_*/t.net.xml`: the network.
   - The junction `center` is at (50, 60) in SUMO coordinates. The stem runs along x ≈ 50, and the bar along y ≈ 60.
   - Real lane lengths are 49.1–49.6 m on the stem and 39.1–39.6 m on each bar arm.
   - It also defines sidewalks, crossings and the four corner buildings.
3. `scenario/behavior_sampler.py`: per-episode agents, routes, styles and spawn timing.
4. `env/sumo_env.py`, the core: reset, spawning, observation, visibility, action application, collision, termination and reward.
5. `state/builder.py`: the 135-dimensional observation.
6. `models/drppo.py`: the recurrent actor-critic and the PPO loss.
7. `experiments/pde/collect_rollouts.py`: rollouts, GAE and truncation bootstrapping.
8. `experiments/pde/train_drppo_baseline.py`: the training loop, in-training evaluation, checkpoints, auto-resume, and post-training checkpoint selection.
9. The PDE machinery: the reduced state ξ, surrogate dynamics f_a, local reward, residuals and collocation.
   - `models/pde/state_builder.py`, `dynamics.py`, `local_reward.py`, `residuals.py`, `collocation.py`.
10. `models/pde/{hjb,soft_hjb,eikonal,cbf,fusion}_aux_agent.py` and the matching `experiments/pde/train_*_aux.py`.
11. `models/rule_based_policy.py`: the reference policy.
12. `experiments/pde/eval.py` and `experiments/pde/run_full_ablation.py`: the evaluation protocol and the job orchestrator.
13. How the tables are made:
    - `scripts/export_tier1_family_tables.py`;
    - `analysis/` (`loader.py`, `metrics.py`, `stats.py`, `tables.py`).

**Support and history (skim and classify)**
- Documentation: `docs/`, `README.md`, `REPO_AUDIT.md`, `CALIBRATION_REPORT.md`.
- `verification/`: phase-by-phase verification scripts and notes, including an older `CODE_REVIEW.md`.
- `scripts/*.sh`: cluster job runners.
- The intent encoder, `experiments/train_intent.py` and `models/intent_style.py`, is not needed (Section 11).

**By the end of Day 1, Vera can explain:**
- the POMDP and the five commands;
- one environment step, from action to reward;
- the observation layout;
- PPO with GAE, and why truncated episodes are bootstrapped;
- what U_φ is, its two channels into the policy, and how the five methods differ;
- what f_a does;
- how runs are evaluated and compared.

---

## 6. The system in one page (orientation; verify against the code)

**Commands.** Every 0.1 s the ego picks one of five commands, and SUMO executes the motion (`env/sumo_env.py:1302–1321`).

| Command | Effect |
|---|---|
| STOP | −5 m/s² |
| CREEP | toward 1 m/s: +0.5 m/s² below it, −1.0 m/s² above it |
| YIELD | −0.5 m/s² |
| GO | +2 m/s², up to 13.89 m/s |
| ABORT | −8 m/s² |

The ego runs in speed mode 0, with SUMO's safety checks off (`sumo_env.py:710`), so it can drive into other agents.

**Scenarios.**

| Scenario | Agents |
|---|---|
| 1a | car |
| 1b | pedestrian |
| 1c | motorcyclist |
| 1d | pothole |
| 2 | car and pedestrian |
| 3 | car, pedestrian and motorcyclist |
| 4 | scenario 3 plus a pothole |
| `_dense` variants | add a third car and a third pedestrian |

- Every primary agent has an "insurance" twin, timed for a slow ego.
- There are six ego maneuvers: stem_right, stem_left, right_left, right_stem, left_right and left_stem.

**Episode end.**
- Terminated by a collision or by success.
- Truncated at 500 steps (50 s).

**Reward per step** (`sumo_env.py:1387–1444`).

| Term | Value |
|---|---|
| Progress | 1.0 · v · dt |
| Time | −0.1 · dt |
| Risk | −3, if TTC_min < 3 s and v > 0.5 m/s |
| Collision | −20 |
| Pothole | −5 |
| ABORT comfort | −0.5 |
| Success | +200 |
| Command switch | −0.05 |
| Right-of-way violation | −2 |
| Shaping | 3 · (d_route(s) − d_route(s′)), where d_route is SUMO's route distance to the exit |

**Observation** (135 = 6 ego + 12 geometry + 6 visibility + 5×22 agents + 1 pothole; `state/builder.py`).
- The top 5 agents are selected by (τ, distance).
- Per agent:
  - relative position and velocity in the ego frame, and heading difference;
  - speed and acceleration;
  - d_cz, d_exit, τ, Δτ;
  - t_cpa, d_cpa, TTC;
  - χ, π_ROW, ν (line of sight), σ;
  - type one-hot and mask.

**Learner: recurrent PPO.**
- One GRU layer of 256 units on the raw observation, with linear actor and critic heads.
- PPO settings:
  - n_steps 4096, 8 epochs, minibatch 128;
  - learning rate 3·10⁻⁴, γ 0.99, λ 0.95, clip 0.2;
  - entropy coefficient 0.01, value coefficient 0.5, gradient norm 0.5.
- 400k steps per run. The `--total_steps` default is 200000, so pass 400000 explicitly.

**Auxiliary critic U_φ.**
- A tanh MLP, 79→256→256→1, on the reduced state ξ ∈ R⁷⁹ (`models/pde/state_builder.py`).
  - ξ layout: ego and distances in 0–7, visibility in 8–11, three agents in 12–77, pothole in 78.
- Loss terms, trained every minibatch:

| Term | Target | Weight |
|---|---|---|
| Anchor | the PPO returns | 1.0 |
| Boundary condition | U = 200 at the state before a success, −20 before a collision | 0.5 |
| PDE residual | on collocation points (real states plus jittered copies) | 0.2 |

- The residual uses f_a(ξ) and r(ξ, a) through a first-order step: U(f_a(ξ)) ≈ U(ξ) + ∇U·(f_a(ξ) − ξ).

**The six methods.**

| Method | Residual | Critic channel (V_ψ ← U, λ 0.25) | Actor channel (forward KL to a physics-derived policy) |
|---|---|---|---|
| DRPPO | none | no | no |
| Hard-HJB | U ln γ + max_a q_a | yes | no |
| Soft-HJB | U ln γ + τ logsumexp(q_a/τ) | yes | yes: softmax(q/τ), τ 1.0, λ 0.1 |
| Eikonal | ‖∇T‖² − c(ξ)², with T the time to arrival | no | yes: softmax(A_eik/τ), A_eik = T(ξ) − T(f_a(ξ)), β 0.1 |
| CBF | ReLU(−max_a[∇U·f_a/dt + α(U + 10)]) | yes | no |
| Fusion | Soft-HJB critic and CBF critic, averaged | yes | yes |

Here q_a = r(ξ, a) + γ ∇U·(f_a(ξ) − ξ).

**Evaluation.**
- **Checkpoints** at 50, 75 and 100 % of training.
- **Selection** after training, on 30 episodes with seeds s + 100000 + k.
- **Final evaluation** of the selected checkpoint:
  - 3 × 100 episodes, with seeds s + 1000/2000/3000 + k;
  - in both deterministic and stochastic modes.
- **Statistics.** The training run is the statistical unit, analysed with Welch tests, Holm correction within each family and metric, and bootstrap CIs (`scripts/export_tier1_family_tables.py`).

**Findings from the old runs.** These came from the defective code. Re-test them; do not assume they survive.
- **Pooled success.**

| DRPPO | Hard-HJB | CBF | Soft-HJB | Eikonal | Fusion |
|---|---|---|---|---|---|
| 0.57 | 0.60 | 0.61 | 0.41 | 0.38 | 0.40 |

- **Significance.** Of 60 method-vs-DRPPO comparisons, 1 was a significant improvement and 12 were significant degradations.
- **Critic channel vs actor channel.**
  - The critic-only methods (Hard-HJB, CBF) were indistinguishable from DRPPO.
  - The actor-coupled methods (Soft-HJB, Eikonal, Fusion) were worse.
- **Actor-KL ablation.** Removing the actor KL from Eikonal on (1b, stem_right) raised success from 0.015 to 0.218 (p = 0.003).
- **Intent encoder.** It had no effect: 74 cells, median |Δ| 0.018, none significant.
- **Timeouts.**
  - In 2_dense, 64–82 % of evaluation episodes ended at the 50 s cap, with zero collisions.
  - In 3/left_right, about 95 % did.

---

## 7. Known defects

**Severity scale.**

| Severity | Meaning |
|---|---|
| Critical | invalidates results for all methods, or the physics prior |
| High | biases results, or one method |
| Medium | biases a subset of the results or the analysis |
| Low | small effect, or cosmetic |

### 7.1 Summary

| ID | Severity | Where | Defect |
|---|---|---|---|
| B1 | Critical | `env/sumo_env.py:810, 885, 897` | SUMO headings (degrees, clockwise from north) used as math headings |
| B2 | Critical | `env/sumo_env.py:1357–1366` | "Collision" means any agent within 2 m of the ego's front-bumper point |
| B3 | High | `state/builder.py:138–144`; `env/sumo_env.py:1230–1245`; `models/pde/dynamics.py:125–131`; `models/pde/collocation.py:71–77` | "TTC" is a miss-distance margin, equal to 0 on any collision course |
| B4 | High | `env/sumo_env.py:903–912, 1252–1256` | Pedestrian tests use absolute coordinates; hesitant and stop-midway styles never trigger |
| B5 | High | `env/sumo_env.py:860–867, 1434–1444` | π_ROW inverted for vehicles; the right-of-way penalty never fires |
| B6 | High (scenarios 1d, 4 only) | `env/sumo_env.py:620–667` | Pothole placed in junction-relative coordinates, compared with absolute positions |
| B7 | Medium | `env/sumo_env.py:977–995, 1373–1380` | Geometry uses nominal 60/50 m arm lengths; the success test can never fire |
| B8 | Medium | `state/builder.py:103–112`; `env/sumo_env.py:824–826` | Top-5 agent selection ranks vehicles that have already left the junction first |
| B9 | Critical | `state/builder.py:97, 108, 135–144`; `models/drppo.py:25`; `models/pde/*_aux_critic.py` | Unbounded, unnormalized features (τ and Δτ up to ~10⁸, TTC up to ~10⁶) fed to the GRU and the critics |
| B10 | High | `experiments/pde/collect_rollouts.py:26, 169`; `scenario/behavior_sampler.py:235–236`; `env/sumo_env.py:194, 355–379` | Training environment never seeded; SUMO launched without `--seed` |
| B11 | Low | `env/sumo_env.py:1381–1384` | Ego missing from the simulation counts as success, with no check that it arrived |
| B12 | High | `models/rule_based_policy.py:54, 58–63` | Reference policy ignores agents on a collision course; its far-zone branch does nothing |
| B13 | Medium | `scenario/behavior_sampler.py:455–456, 482, 498–509` | Spawn timing inverted for pedestrians starting on right_out; dense third pedestrian can overlap another |
| B14 | Critical | `models/pde/dynamics.py:96–140` (110–111) | Surrogate holds relative velocity fixed, so predicted TTC is identical for all five commands |
| B15 | High | `models/pde/dynamics.py:96–140`; `models/pde/collocation.py:129–136` | Empty agent slots receive non-zero values in f_a(ξ) and in collocation points |
| B16 | High | `models/pde/dynamics.py:120–123` | With ε = 10⁻⁶, Δτ jumps by ~10⁷ between STOP and GO for a stopped ego (special case of B9) |
| B17 | Low | `models/pde/dynamics.py:54` | Surrogate CREEP decelerates at 0.5 m/s² vs 1.0 in the environment |
| B18 | Low | `models/pde/dynamics.py:18–20` | "Non-negative" smooth clamp returns values down to −0.05 |
| B19 | Low | `models/pde/state_builder.py:94` vs `dynamics.py:95–142` | ξ[7] uses all agents at ξ but only the 3 tracked agents at f_a(ξ) |
| B20 | Critical (Eikonal) | `models/pde/eikonal_aux_agent.py:253–298, 512, 82` | Eikonal replay buffers are built from shuffled minibatches as if chronological; wrong `done` key; T_max shorter than an episode |
| B21 | High | resume block of every `train_*.py` (e.g. `train_soft_hjb_aux.py:145–150, 189–206`) | Auto-resume rebuilds agents with class defaults and truncates the logs |
| B22 | Low | `models/pde/eikonal_aux_agent.py:20` vs `562` | Docstring states the KL direction opposite to the code |
| B23 | Medium | `scripts/export_tier1_family_tables.py:287–305` | Pairwise family lists every pair twice before Holm correction |
| B24 | Medium | every `train_*.py` (e.g. `train_soft_hjb_aux.py:246`) | Logged `mean_reward` = Σ of GAE returns / number of episodes, which is meaningless |
| B25 | Medium | `analysis/metrics.py:11–56` | `final_*` metrics come from training rollouts, not from evaluation |
| B26 | Decision | `scripts/export_tier1_family_tables.py:75–84` | Per-run score averages deterministic and stochastic evaluation |
| B27 | High | `requirements.txt` | SUMO version not pinned |
| E1–E4 | Efficiency | Section 7.7 | Duplicate checkpoint evaluation; SUMO relaunched every episode; diagnostic prints; repeated TraCI queries |

### 7.2 Environment (`env/sumo_env.py`, `scenario/`)

**B1. Heading convention (Critical).**
- **Defect.**
  - `getAngle` returns degrees clockwise from north. The code sets ψ = radians(angle) at 810 (ego), 885 (vehicles) and 897 (pedestrians).
  - It then forms direction vectors (cos ψ, sin ψ), which assumes counter-clockwise from east. Every direction vector is therefore mirrored about the line y = x.
- **What it corrupts.**
  - Relative velocities, t_cpa, d_cpa and TTC: in the observation, the reward's risk term, the rule-based gate and ξ.
  - The ego-frame rotation R(−ψ_e) (`state/builder.py:114`), so even relative positions are expressed in a wrong frame.
  - e_ψ (1011), the sign of ψ̇ and κ (811–814, 999), and the intent-history features (1125–1153).
- **Evidence.**
  - Cosine between an agent's actual displacement direction and the code's direction vector: audit +0.02 (12,673 moving participant-steps); probe +0.006 and −0.026 (3,264 and 8,240). With ψ = π/2 − radians(angle) it is +0.99.
  - Audit: median 1 s prediction error of the surrogate, for agents with TTC < 5 s; in brackets, the ratio to predicting "nobody moves".

| Agent type | As implemented | Heading corrected |
|---|---|---|
| Vehicles | 14.9 m (1.42) | 1.0 m |
| Pedestrians | 3.4 m (1.35) | 0.4 m |
| Motorcycles | 15.8 m (1.40) | 1.1 m |

- **Fix.**
  - One helper, `psi = wrap(pi/2 - radians(angle))`, used at all three sites.
  - Then re-read every consumer of `psi`: 811–814, 1011, 1125–1153, 1230–1245, and `state/builder.py:95, 114, 131, 133`.
- **Test.**
  - A car on stem_in (heading north) has ψ ≈ π/2; on left_in (heading east), ψ ≈ 0.
  - The displacement-direction cosine exceeds 0.98 for moving agents.

**B2. Collision definition (Critical).**
- **Defect.**
  - Lines 1357–1366 end the episode as a collision when any agent is within `d_coll` = 2 m of the ego's SUMO position, which is the centre of the front bumper.
  - SUMO's own check (611–618) reads only `getCollidingVehiclesIDList`.
- **Evidence (audit).**
  - Rule-based policy, 100 cluster-seed episodes per cell:

| Cell | Collision rate, 2 m test | Collision rate, body contact |
|---|---|---|
| 1b/stem_right | 0.77 | 0.19 |
| 2/stem_right | 0.62 | 0.29 |
| 4/stem_right | 0.60 | 0.31 |

  - On 1b/stem_right, 65 of 77 recorded collisions had the ego stopped and no contact in the following second. Success under the contact test is 0.80 instead of 0.22.
  - For learned policies on 1b/stem_right, 55 % of recorded collisions were a stopped ego with no contact.
  - The geometric cause: on the right-turn exit edge, pedestrians walk 1.92 m from the centre of the ego lane.
- **Fix.** A terminal collision is body contact, or a collision SUMO reports.
  - Ego body: the 4.0 × 1.8 m rectangle behind the front bumper, oriented with the corrected heading, enlarged by 0.3 m.
  - Vehicles: oriented-rectangle overlap with their own length and width (`traci.vehicle.getLength`/`getWidth`).
  - Pedestrians: the person's position (or a 0.25 m disc) inside the enlarged ego body.
  - SUMO: any collision `traci.simulation.getCollisions()` reports involving the ego; this includes vehicle–person collisions.
  - Keep the 2 m test as a logged, non-terminal near-miss counter, in `info` and in `eval_metrics.csv`.
- **Test.**
  - A stopped ego with a pedestrian passing 1.92 m from the lane centre gives no collision and one near-miss.
  - An ego driven into a stopped car registers a collision within one step of contact.

**B3. What "TTC" computes (High).**
- **Defect.**
  - TTC_i = max(d_cpa − 2, 0)/‖Δv‖, with t_cpa clipped to [0, 3] s. That is the predicted miss distance beyond 2 m, divided by relative speed.
  - It is 0 for every agent on a collision course, however far away, and it is large when agents close slowly.
  - The same formula appears in four places (see the table).
- **Fix (recommended).** Compute the true time to the 2 m safety radius:
  - take the smallest t ≥ 0 with ‖Δp + Δv t‖ = d_safe;
  - 0 if the agent is already inside the radius;
  - a cap of T_cap = 10 s if there is no solution or the agents separate.
  - Implement it once, in numpy and torch versions, and call it from all four places. Keep t_cpa and d_cpa as features.
  - The 3 s thresholds in the reward and the rule-based policy then mean what they say.
- **Test.**
  - Head-on at 10 m, closing at 5 m/s: TTC = 1.6 s.
  - Parallel at equal speed: T_cap.
  - Passing with a 5 m miss: T_cap.
  - Already within 2 m: 0.

**B4. Pedestrian geometry in the wrong frame (High).**
- **Defect.**
  - Lines 904–912 decide "in crosswalk" (π_ROW = 1.0) and the pedestrian's d_cz with |x| < 8 and |y| < 10 in absolute coordinates, but the junction is at (50, 60).
  - Lines 1255–1256 trigger the `hesitant` and `stop_midway` styles with |x| < 12 and |y| < 12, also absolute.
  - Line 1252 applies these styles to `ped0` only.
- **Evidence (probe).** Pedestrian-steps that pass the code's tests vs the junction-relative tests:

| Cell | Pedestrian-steps | Code's tests | Junction-relative tests |
|---|---|---|---|
| 1b/stem_right | 2,481 | 0 | 515 (crossing) / 808 (near centre) |
| 4/stem_left | 4,677 | 0 | 1,661 / 2,275 |

  - Pedestrian π_ROW is therefore always 0.5, so the pedestrian ROW penalty never fires.
  - The pedestrian "d_cz" is x − 5, the distance from the west end of the map.
  - Two of the seven pedestrian styles never execute.
- **Fix.**
  - Use SUMO's own geometry: a person is on a crossing if `traci.person.getRoadID(pid)` starts with `:center_c`, and on a walking area if it starts with `:center_w`.
  - Compute d_cz as the distance to the nearest crossing (`traci.lane.getShape(":center_c<k>_0")`).
  - Otherwise subtract `self._junction_offset`.
  - Keep hesitation and stop-midway state per pedestrian, not in the ped0-only counters.
- **Test.**
  - A scripted pedestrian on the stem crossing has in_crosswalk True, π_ROW 1.0 and d_cz 0.
  - A `stop_midway` pedestrian's speed drops to 0 for its stop duration near the crossing.

**B5. Right-of-way feature and penalty (High).**
- **Defect.**
  - Lines 863–865 set π_ROW = 0.2 when the agent's road has higher priority than the ego's, and 0.8 otherwise.
  - That is inverted relative to the pedestrian convention (1.0 = the agent has priority), and relative to the penalty at 1434–1444, which requires π_ROW > 0.5.
  - Priorities come from the current edge, so they flip as the ego enters the junction.
- **Evidence (probe).**
  - With the ego on stem_in and a vehicle on left_in or right_in, π_ROW was 0.2 in 1,309 of 1,309 samples.
  - The ROW penalty fired 0 times in 6,231 steps over four cells: 1a/stem_right, 2/stem_right, 2_dense/right_left and 4/stem_right.
- **Fix.**
  - Define π_ROW as "the agent has priority over the ego" (0.8, 0.2, or 0.5 when undetermined).
  - Derive it from the ego's maneuver (the logic of `_ego_must_yield`, 1323–1336) and the agent's approach: left_in/right_in vs stem_in, or a pedestrian on a crossing.
  - Do not use the instantaneous edge.
  - Once fixed, the penalty will start firing, so the reward changes; record this in `CHANGES_V2.md`.
- **Test.** Ego on stem_in, a car on right_in within 15 m, the ego within 3 m of the conflict zone at more than 1 m/s: the −2 penalty applies.

**B6. Pothole frame (High, but only for scenarios 1d and 4).**
- **Defect.**
  - `_randomize_pothole` (631–651) draws the centre in junction-relative coordinates: for a stem start, x ∈ [−2, 2] and y ∈ [−40, −5].
  - `_in_pothole` and `_dist_to_pothole` (620–629) compare it with absolute ego positions.
  - The polygon added to SUMO (653–667) is in the same wrong frame.
  - The sampler's own pothole (`behavior_sampler.py:581–586`, applied at 604–609) is overwritten.
- **Evidence.**
  - Probe, 4/stem_left, 6 episodes: centres at x ∈ [−1.7, 1.2] and y ∈ [−39.3, −17.7]. That is about 50 m west of the stem and below the map. The ego's closest approach was 17.7–67 m.
  - Audit: 12 replayed episodes of scenarios 3 and 4 were identical. Scenario 4 equals scenario 3 plus an uninformative distance feature.
- **Fix.**
  - Place the pothole on the ego's start lane: pick an arc length on `traci.lane.getShape(<start lane>)` and convert it to absolute coordinates.
  - Use the same frame everywhere.
  - Consider a signed along-route distance for d_pothole, because the surrogate treats ξ[78] as distance ahead (`dynamics.py:93`).
- **Scope.** Needed only if 1d or 4 is in the grid; Section 11 leaves them out.

**B7. Arm lengths and the success test (Medium).**
- **Defect.**
  - `_get_geom_vis` (977–995) takes the remaining distance on the current edge from `self._stem_len`/`self._bar_len`, which are 60 and 50 m (node distances). The real lanes are 49.1–49.6 and 39.1–39.6 m. As a result:
    - d_cz ≈ true + 0.4–0.9 m;
    - d_stop ≈ true + 5.4–5.9 m, so it reads about 5.5 m at the stop line;
    - d_exit drops to ≈ 0 inside the junction, then jumps to 50–60 m on the exit edge, a saw-tooth along the route. The surrogate shaping uses ξ[d_exit] (`local_reward.py:117–120`).
  - The success test at 1375–1380 (`lane_pos > exit_len − 10`, with exit_len 50 or 60) can never be met. Every recorded success is the ego being removed at the end of its route (1381–1384).
- **Fix.**
  - Use `traci.lane.getLength(traci.vehicle.getLaneID("ego"))` and the internal-lane lengths.
  - Define d_cz, d_stop and d_exit monotonically along the route.
  - Make success explicit, e.g. the ego in `traci.simulation.getArrivedIDList()`, or past a fixed point on the exit edge.
- **Test.**
  - d_stop is 0 ± 0.5 m at the stop line.
  - d_exit is non-increasing over a scripted GO episode.
  - Success is detected through the explicit test.

**B8. Agent ranking (Medium).**
- **Defect.**
  - Agents are ranked by τ_i = d_cz,i / max(v_i, 10⁻⁶) (`state/builder.py:103–112`).
  - Vehicles on any *_out edge get d_cz = 0 (824–826), hence τ = 0, and are ranked first even though they have left the conflict.
- **Evidence (probe).**
  - Exited vehicles fill 30 % of the agent slots in 1a/stem_right, and 8–13 % in 2/stem_right, 2_dense/right_left and 4/stem_right.
  - When more than five agents are present, an approaching agent was dropped while an exited vehicle was kept:

| Cell | Steps with more than five agents | Steps where an approaching agent was dropped |
|---|---|---|
| 2_dense/right_left | 476 of 1,835 | 208 |
| 4/stem_right | 339 of 1,776 | 143 |

- **Fix.** Rank by conflict relevance, e.g. the corrected TTC from B3 and then distance, with agents past the conflict zone last.
- **Test.** In a scripted dense state, an exited vehicle never displaces an approaching one.

**B10. Seeding (High for reproducibility).**
- **Defect.**
  - The training environment is reset without a seed (`collect_rollouts.py:26, 169`).
  - The behavior sampler therefore uses `np.random.RandomState()`, seeded from OS entropy (`behavior_sampler.py:235–236`), and the environment's own RNG is an unseeded `default_rng()` (194).
  - SUMO is launched without `--seed` (355–379), so its driver-imperfection noise uses the same default seed in every episode.
  - `--seed` reaches only the torch and numpy global states. Training runs cannot be reproduced from their seed.
- **Fix.**
  - Seed the environment once, before the training loop: `env.reset(seed=args.seed)` followed by unseeded resets, or pass an RNG into `SumoEnv`.
  - Pass `--seed <episode seed>` to SUMO, drawn from the environment's RNG.
  - Record the seeds in `meta.json`.
- **Test.** Two 5k-step runs with the same seed produce identical first-iteration rollouts (compare hashes of actions and observations); different seeds differ.

**B11. Ego missing counted as success (Low).**
- **Fix.**
  - Assert that the ego is in the simulation after `reset()`.
  - Count success only on arrival.
  - Flag "ego missing without arrival" as an error.

**B12. Rule-based reference (High for the baseline).**
- **Defect.**
  - Line 54 keeps only agents with 0.01 < TTC < 10. Under the current definition, the agents on a collision course have TTC = 0, so exactly those are ignored.
  - Lines 58–63 return GO in both branches of the far-zone test.
- **Evidence (audit, 40 episodes per pedestrian cell).** Counting collision-course agents:
  - lowers the contact-collision rate from 0.24 to 0.05 on average;
  - raises timeouts from 0.15 to 0.28.
- **Fix.**
  - After B3, STOP whenever any active agent has TTC < 3 s.
  - Then either implement the far-zone branch as intended, or delete it and describe the policy as a pure TTC gate. Document the final rule.
- **Test.** Unit tests on hand-built observations.

**B13. Pedestrian spawn placement (Medium).**
- **Defect.**
  - Departure positions are computed as if each pedestrian starts at the far end of its first edge: `depart_pos = 38 − travel − 3` at 455–456, 482 and 505.
  - That is right for left_in, whose position 0 is at the west end. It is inverted for right_out, whose position 0 is at the junction: a pedestrian meant to start far away starts beside the junction, and vice versa.
  - In dense scenarios, the third pedestrian draws a random route (498) and can start on top of another. SUMO logged "Collision of person 'ped0' and person 'ped2', lane='left_in_0', time=1.70".
- **Fix.**
  - Compute the desired distance to the junction, d*.
  - Set the position to edge length − d* on *_in edges and to d* on *_out edges.
  - Keep at least 2 m between pedestrians at departure.
- **Test.**
  - For both routes, arrival at the crossing falls within the intended window, ±1 s.
  - No two persons start within 2 m of each other.

### 7.3 Observation scale (`state/builder.py`, networks)

**B9. Unbounded, unnormalized inputs (Critical).**
- **Defect.**
  - τ_i, τ_e and Δτ divide by max(v, 10⁻⁶), so any stationary agent, or a stationary ego, produces values of ~10⁷–10⁸.
  - TTC with ‖Δv‖ ≈ 0 produces ~10⁶.
  - Sentinels (d_occ 200, d_pothole 100) and raw distances of 50–90 m sit beside unit-scale features.
  - Nothing is normalized. The GRU (`models/drppo.py:25`) and the tanh critics (`models/pde/hjb_aux_critic.py:18–24` and the others) receive raw values.
- **Evidence (probe).**
  - Maxima: τ 8.8·10⁷, Δτ 8.8·10⁷, TTC 6.0·10⁶.
  - Steps with any feature above 10⁶: 8.7 % in 1b/stem_right and 36.5 % in 4/stem_left.
  - Such inputs saturate the GRU gates and the tanh units, which then have zero gradient. The networks see a discontinuous input whenever anything stands still.
- **Fix.**
  1. Cap time-like features at the source, with one helper shared by `state/builder.py`, `dynamics.py` and `collocation.py`:
     - τ ∈ [0, 20] s, computed with max(v, 0.1);
     - Δτ ∈ [−20, 20] s;
     - TTC ∈ [0, 10] s.
  2. Scale inputs inside the networks with a fixed per-feature affine map, set from physical ranges and saved in the checkpoint:
     - in `RecurrentActorCritic.forward` and in each critic's `forward`;
     - ∇_ξU then stays with respect to physical ξ, and the surrogate keeps working in physical units.
  - Do not normalize inside the environment: the rule-based policy reads physical TTC from the observation.
- **Test.**
  - Over 50 rule-based episodes per cell, every observation and ξ entry is finite and within its documented range.
  - Scaled network inputs lie roughly in [−5, 5].

### 7.4 Surrogate dynamics and PDE machinery (`models/pde/`)

**B14. Action-blind relative velocity (Critical for the physics prior).**
- **Defect.**
  - `one_step` moves each agent with the old relative velocity (110–111) and never updates Δv, so the ego's speed change never reaches the agent block.
  - In the simulator, a change in ego speed passes one-for-one into the relative velocity (audit: slope −1.00, r = −0.98, 114,548 transitions).
- **Evidence.**
  - Predicted TTC_min is identical for all five commands: on 198,221 transitions (audit), and on 100 % of 6,231 states in four cells (probe).
  - Hence the Eikonal safety factor in c(ξ) (`residuals.py:123–142`) and the surrogate's risk and ROW terms (`local_reward.py:92–107`) cannot tell STOP from GO.
- **Fix.** In the ego frame (x forward), for active slots only:
  - Δv′ = Δv − (v′ − v, 0);
  - Δp′ = Δp + (Δv − (½(v′ − v), 0))·dt;
  - then recompute t_cpa, d_cpa and TTC with the B3 helper. Optionally rotate by −ψ̇·dt.
- **Test.**
  - For an agent ahead on a collision course, TTC′ under GO is below TTC′ under STOP.
  - The 1 s position error against the simulator is close to the "heading corrected" row of B1.

**B15. Empty agent slots (High).**
- **Defect.**
  - The mask check at `dynamics.py:99` applies to the whole batch (`mask.sum() < 0.5`). Whenever any state in the batch has agent k, every state gets slot k's t_cpa, d_cpa and TTC recomputed.
  - For empty slots this writes d_cpa = 0.001 and TTC = −48.75; the negative value comes from the smooth clamp (B18).
  - Collocation jitter (`collocation.py:129–136`) adds noise to empty slots too, creating phantom agents with mask 0.
- **Evidence (probe).** The one-step increment is −48.75 in every empty slot, against a median |ΔTTC| of 0.04–0.07 s in real slots. These increments enter ∇U·(f_a(ξ) − ξ) in every residual.
- **Fix.**
  - Update per row with `torch.where(mask > 0.5, new, old)`.
  - Do not jitter masked slots.
- **Test.** f_a(ξ) and the jittered collocation points leave empty slots exactly zero.

**B16. Δτ jump between actions (High; special case of B9).**
- **Evidence (probe).** For a stopped ego, ξ′ under GO and under STOP differ in Δτ by a median 1.0·10⁷–2.6·10⁷ (max 3.6·10⁷). The largest coordinates of f_a(ξ) − ξ are the Δτ slots: ξ indices 22, 44 and 66.
- **Fix.** Use the B9 caps inside `dynamics.py:120–123`.

**B17. CREEP mismatch (Low).**
- **Defect.**
  - The environment (1309–1315) accelerates at +0.5 m/s² below 1 m/s and decelerates at −1.0 m/s² above it.
  - The surrogate uses `clamp(1 − v, −0.5, 0.5)`, a velocity error used as an acceleration.
- **Fix.** a = clip((1 − v)/dt, −1.0, 0.5).

**B18. Smooth clamp (Low).**
- **Defect.** ½(x + √(x² + 0.01)) − 0.05 tends to −0.05 as x → −∞.
- **Fix.** The surrogate never needs gradients: U is differentiated only with respect to its input at ξ. A hard clamp is therefore fine everywhere in `dynamics.py`.

**B19. TTC_min definition at ξ vs f_a(ξ) (Low).**
- **Defect.** ξ[7] at the current state is the environment's minimum over all agents (`state_builder.py:94`), while f_a(ξ)[7] is the minimum over the three tracked slots (`dynamics.py:95–142`).
- **Fix.** Compute both from the same set of agents, or document the difference.

### 7.5 Method-specific and training-loop defects

**B20. Eikonal grounding data (Critical for Eikonal).**
- **Defect.** `update_replay_buffers` (253–298) walks the batch "in chronological order", cuts trajectories at terminal flags, and labels states with steps-to-success (`seg_end − t`) or T_max.
  - It is called inside `train_step` (512) with the minibatch, and the training loop draws minibatches with a random permutation (`train_eikonal_aux.py:289–300`). The consequences:
    - segments are random sets of states from different episodes;
    - the countdown labels are positions in the shuffled minibatch;
    - states from successful episodes are labeled T_max;
    - each state is inserted again in every epoch (8 times per iteration), with a different label.
  - It reads `extra["done"]` (270), but `collect_rollouts` provides `done_arr`, so timeouts never end a segment.
  - T_max = 100 macro-steps (82), while successful episodes can last up to 499 steps. A slow success is therefore labeled as taking longer than a collision.
- **Evidence (audit, consistent with this).**
  - The Eikonal target policy was nearly uniform: largest action probability 0.22–0.24 against 0.20 for uniform, normalized entropy 0.86–0.90.
  - Eikonal had the lowest pooled success (0.38), and it failed by freezing.
- **Fix.**
  - Call `update_replay_buffers` once per iteration on the full, unshuffled rollout, before the minibatch loop, and remove the call from `train_step`.
  - Read `done_arr`.
  - Set T_max at or above the episode length (e.g. 600), or switch to discounted time.
  - Check whether `_compute_grounding_data` (353–450) is used; if it is, fix it the same way.
- **Test.** On a synthetic rollout with known episode boundaries, the buffer labels equal the true steps-to-success, and each state is inserted once per iteration.

**B21. Auto-resume (High if any run can be interrupted, e.g. on spot or preemptible machines).**
- **Defect.** When a step-200000 or step-300000 checkpoint exists, every `train_*.py` rebuilds the agent with `type(policy).from_checkpoint(path)`, which passes only architecture keys to the constructor.
  - Every other hyperparameter reverts to its class default. The Soft-HJB defaults (`soft_hjb_aux_agent.py:48–49`) are λ_align 0.05 and τ 0.1, against the configured 0.1 and 1.0.
  - CLI overrides, such as the λ sweeps, are lost.
  - Eikonal's ALM multipliers and replay buffers are not restored.
  - The CSV logs are opened in write mode before the resume check (`train_soft_hjb_aux.py:145–150`), so the first part of the learning curve is erased.
  - RNG states are not restored.
- **Fix.**
  - On resume, construct the agent exactly as for a fresh run, then call `agent.load(path)`.
  - Save and restore RNG states, ALM state and replay buffers.
  - Open the logs in append mode when resuming.
  - Before trusting any old run, check its log for `[resume]`.
- **Test.** Train 3 iterations, stop, resume. The hyperparameters, and with fixed seeds the next rollout, match an uninterrupted run.

**B22. KL direction in the Eikonal docstring (Low).**
- **Defect.** Line 20 says KL(π_θ‖π_eik), but `F.kl_div(log π_θ, π_eik)` at 562 computes KL(π_eik‖π_θ). That is the forward KL, as in Soft-HJB and Fusion.
- **Fix.** Correct the docstring.

### 7.6 Analysis and reproducibility

**B23. Duplicate pairs in a Holm family (Medium).**
- **Defect.** The PDE-vs-PDE family iterates over ordered pairs (287–291), so A–B and B–A are both tested. Holm then runs over twice the true number of hypotheses, which inflates the corrected p-values (conservative).
- **Fix.** Use `itertools.combinations`.

**B24. `mean_reward` (Medium).**
- **Defect.** `mean_reward` = Σ_t (GAE return-to-go) / number of episodes. It is not an episode return. The analysis' `final_mean_reward` reads it.
- **Fix.** Log the mean undiscounted return of completed episodes, and stop using the old column.

**B25. `final_*` metrics (Medium).**
- **Defect.** `analysis/metrics.py` computes them from the last 10 % of training iterations, i.e. stochastic rollouts during exploration.
- **Fix.** Use the evaluation CSVs for headline numbers, and label training-window metrics as such.

**B26. Deterministic vs stochastic evaluation (decision).**
- **Issue.** `load_run_metrics` (75–84) averages the 3 seeds × 2 modes into one number per run.
- **Decision needed.** Choose the primary metric (recommended: deterministic), report the other separately, and record the choice in `CHANGES_V2.md` before looking at new results.

**B27. Simulator version (High for reproducibility).**
- **Fix.** Pin `eclipse-sumo==1.26.0`; the cluster runs used it (`scripts/submit_tier1.sh`).
- **Evidence (audit).**
  - Under SUMO 1.18, `slowDown` braking takes effect at half the commanded rate: STOP −2.5, YIELD −0.25 and ABORT −4 m/s².
  - Cluster results replay exactly under 1.23–1.28 (619 of 619 episodes under 1.26), and not under 1.18.

### 7.7 Efficiency (helps the deadline; not correctness)

**E1. Duplicate checkpoint evaluation.**
- **Issue.** Checkpoint selection evaluates the step-400000 checkpoint and "final", which are the same weights (e.g. `train_soft_hjb_aux.py:343–387`).
- **Fix.** Drop one. This saves 30 episodes per run.

**E2. SUMO relaunched every episode.**
- **Issue.** Every `reset()` closes and relaunches SUMO (673–674).
- **Fix.** `traci.load([...])` with the same options, or a persistent connection, cuts the per-episode overhead.
- **Before adopting.**
  - Verify that outcomes on fixed seeds are identical.
  - `env` and `eval_env` share TraCI's default connection. Never interleave their steps, and use labels if both stay open.

**E3. Diagnostic prints.**
- **Issue.** `[POTHOLE DIAG]` is printed on every reset (751–755), and `[shaping_diag]` on every success (1421–1427).
- **Fix.** Remove both.

**E4. Repeated TraCI queries.**
- **Issue.** `_get_ego` and `_get_agents` run twice per step, in `_get_raw_obs` and again in `_compute_ttc_min` (1231–1232). `_compute_los` also loops over all vehicles for every agent.
- **Fix.** Reuse the step's results.

### 7.8 Design limitations: document them; do not change them before the deadline unless Vera decides to

**D1. Shaping discount.**
- **Issue.** The shaping uses γ_shaping = 1 while PPO discounts with γ = 0.99. That is not potential-based shaping for the discounted objective, so the comments claiming policy invariance are wrong (`sumo_env.py:68–80`, `local_reward.py:16–32`, `configs/reward/default.yaml`).
- **Why.** Write F = Φ(s′) − Φ(s) = [γΦ(s′) − Φ(s)] + (1 − γ)Φ(s′), with Φ = −d_route:
  - the bracket leaves the optimal policy unchanged;
  - the remainder is −w(1 − γ)·d_route(s′) = −0.03·d_route per step;
  - so the optimal policy is that of the unshaped reward plus a distance-proportional per-step penalty: −1.5 per step at 50 m, against −0.01 for the time penalty.
- **Action.** Describe it as such. Switching to γ_shaping = γ, with Φ = 0 at terminal states, is a design change; it is not for this deadline.

**D2. Return scale and the shared trunk.**
- **Issue.** Returns are unnormalized (order 10²), and the value loss (coefficient 0.5) shares the GRU with the actor under a 0.5 gradient-norm clip. Value gradients may dominate the trunk.
- **Action.** Log the per-term gradient norms in the pilot. If the value term dominates, normalize the value targets.

**D3. No backpropagation through time.**
- **Issue.** Recurrent PPO trains with sequence length 1, from stored hidden states (`models/drppo.py:43–55`). There is no backpropagation through time, and the stored states go stale over 8 epochs.
- **Action.** Describe the model accurately.

**D4. Critic channel and the return anchor.**
- **Issue.** U is anchored with weight 1.0 to the same returns as V, while the residual has weight 0.2. The critic channel is therefore largely a second fit of the same returns.
- **Why it matters.** It likely explains why the critic-only methods matched DRPPO. It matters for interpretation, not as a bug.

**D5. The Eikonal residual's gradient.**
- **Issue.** It sums squared derivatives over all 79 coordinates, which have mixed units (m, m/s, s, rad, probabilities). That is not an Eikonal equation in any physical space.
- **Action.** State it as a limitation. A defensible variant restricts the gradient to the path coordinate.

**D6. CBF barrier.**
- **Issue.** The barrier is h = U + 10, with U a value function. "Safe" therefore means "value above −10", which mixes performance and safety.

**D7. Occlusion.**
- **Issue.** Occlusion is a feature, not a perception limit. Occluded agents are observed exactly; ν and σ are only features, and there is no masking, detection radius or noise.

**D8. Smaller semantics.**
- dt_seen is the time since the earliest current agent appeared (1069–1074), not "since last seen".
- g_turn is always [0, 0, 1], even for left turns.
- α_cz is a 20-sample Monte Carlo estimate (1039–1051). It is noisy at every step and consumes the environment RNG.
- `w_time` is applied per second, while the YAML comment says per step.

**D9. Silent failures.**
- **Issue.** `env/sumo_env.py` has 45 `except Exception` handlers, 25 of which only `pass`. A failed `traci.vehicle.add` silently removes an agent from the episode.
- **Action.** Count and log these failures per episode.

### 7.9 Checked and found correct (no action)

- **GAE.**
  - Truncation is bootstrapped with V(s_T) (`collect_rollouts.py:126–131, 182–218`).
  - Terminal steps use 0.
  - Advantages are normalized per rollout.
- **GRU reset.** The hidden state is reset at every episode start, in rollouts and in evaluation (`collect_rollouts.py:27, 171`; evaluation loops call `reset_hidden()`).
- **Minibatch alignment.** ξ, returns, terminal masks and observations are indexed with the same permutation (`train_soft_hjb_aux.py:222–235` and siblings).
- **No selection on test episodes.**
  - Checkpoint-selection seeds (s + 100000 + k) are disjoint from final-evaluation seeds (s + 1000/2000/3000 + k).
  - Evaluation ranges of different training seeds partly overlap, e.g. 1042–1141 for seed 42 and 1123–1222 for seed 123. This is harmless.
- **Commands.** STOP, YIELD, GO and ABORT are realized exactly under SUMO ≥ 1.23 (audit, scripted probe).

---

## 8. Phase 2: review the whole codebase for further defects (Days 2–3, alongside the fixes)

Claude: Section 7 is what has been found, not everything. Review every core file (Section 5) and the analysis scripts systematically.

**Method**
1. For each file, write down its contract: inputs, outputs, units, frames, shapes. Check every line against it.
2. Cross-check every quantity computed in more than one place for consistency:
   - TTC, τ, d_cz, π_ROW;
   - reward terms, and success and collision flags;
   - seeds and hyperparameters.
3. Probe as well as read. Write scripted episodes that make each feature take a known value, then print and assert. The bundle's probes are a starting point.

**Checklist**
- **Frames and units.** Absolute vs junction-relative vs ego frame; degrees vs radians; heading conventions; per-second vs per-step quantities; from which end each lane position is measured.
- **Time indexing.**
  - Pairing of o_t, a_t, r_t, done_t, ξ_t and the success and collision masks.
  - Terminated vs truncated.
  - Which state each boundary-condition label refers to.
- **Masks and padding.** Every read and write of agent slots.
- **Numerical ranges.** Divisions by ε, sentinels, clamps, NaN and Inf.
- **Randomness.**
  - Every RNG: numpy global, RandomState, default_rng, torch, `random`, SUMO.
  - Who seeds each one.
  - Whether evaluation consumes the training stream.
- **Configuration drift.** YAML vs CLI defaults vs class defaults vs orchestrator flags vs checkpoint config.
- **Checkpoint and resume.** What is saved, and what is restored.
- **SUMO/TraCI semantics.**
  - `setSpeed` (persistent) vs `slowDown` (temporary); speed mode 0.
  - `departPos` on *_in vs *_out edges; person stages, and what `arrivalPos=-1` means.
  - The collision APIs.
  - Junction internal edges (`:center_*`).
- **The shared TraCI connection** between `env` and `eval_env`.
- **Silent exception handlers** (D9).
- **Logging and metrics.** What each CSV column really contains, and what the analysis reads.
- **Statistics.** Unit of analysis, test families, multiplicity, CI method, what is pooled.
- **Dead code** and documentation that contradicts the code.

**Report.** Write `docs/REVIEW_V2.md`, with one entry per finding:
- an ID (N1, N2, …) and a severity;
- file:line and what is wrong;
- evidence: a probe output or a minimal reproduction;
- the proposed fix and its test.

Rank the entries by severity. Fix nothing from the review without Vera's go-ahead. The fix list for the reruns is frozen at the end of Day 3.

---

## 9. Phase 3: fixing order, tests, freeze (Days 2–4)

**Order (dependencies first)**
1. B27 and B10: a pinned, reproducible environment.
2. B1 (heading) → B3 (TTC helper) → B2 (contact test; needs B1) → B12 (rule-based policy; needs B3).
3. B4, B5, B7, B8, B11, B13.
4. B9 and B16: caps, and input scaling inside the networks.
5. B14, B15, B17, B18, B19: the surrogate, using the same TTC helper and caps as the environment.
6. B20, B21, B22.
7. E1–E4 and B23–B26.
8. B6, only if a pothole scenario stays in the grid.

Run the tests and commit after each step.

**Regression probes.** After all fixes, rerun `probe_env.py` and `probe_surrogate.py` from the bundle. Expected results:
- heading cosine above 0.98;
- pedestrian crossing detections above 0;
- π_ROW above 0.5 for vehicles with priority, and the ROW penalty firing in conflicts;
- no feature above its cap;
- TTC differing across actions in conflict states;
- empty slots exactly zero;
- exited vehicles never displacing approaching ones.

**Freeze (end of Day 3).**
- Commit `config_frozen_v2.yaml` and the new lock.
- Finish `docs/CHANGES_V2.md`.
- Tag the commit `v2-freeze`.
- Every run in `results_v2/` must come from this commit; `meta.json` already records `git_hash`.

**Smoke tests (Day 4 morning).**
- 5k steps for each of the six trainable methods on one pedestrian cell.
- `eval.py` with 5 episodes on each resulting checkpoint.
- The analysis pipeline run end to end on the smoke outputs.

---

## 10. Phase 4: pilot (Day 4)

- **Throughput.** Run the intended concurrency (e.g. 14 jobs on a 32-vCPU machine) for one hour, and record seconds per iteration for each method and cell.
  - Old measurements: a dense Fusion run took 2.0 h alone on 2 vCPUs (~67 s per iteration), DRPPO about 1.0 h, and Fusion on 2/stem_right about 1.4 h.
  - On the shared cluster, iterations ran at 485–773 s, about 8× slower, under contention. Measure; do not assume.
- **Learning sanity.** Train DRPPO and Soft-HJB for the full 400k on 1a/stem_right and 2/stem_left, seed 42. Check that:
  - losses are finite;
  - success rises;
  - no feature leaves its range;
  - the auxiliary residuals fall.
- **Reward decomposition.** Log the per-episode sum of each reward term (progress, time, risk, collision, success, shaping, ROW, switch), split by outcome. This shows whether waiting is cheaper than committing (D1, and the old 2_dense timeouts).
- **Rule-based reference.** Evaluate it on every cell (600 episodes per cell; minutes).
- **Go/no-go.** Set the seed count and the final cell list here, from throughput alone, before comparing any methods.

---

## 11. What to run, and what not to

**Recommendation: do not rerun everything.**
- The old program was about 1,700 Tier 1 jobs plus about 1,500 more in the other tiers.
- A 4–6 page paper needs one main comparison, one mechanism ablation and one validation of the physics prior.

**C1. Core comparison (must).**
- **Grid.** 6 trainable methods × 6 cells × 5 seeds × 400k steps = 180 runs, without the intent encoder.
  - Methods: DRPPO, Hard-HJB, Soft-HJB, Eikonal, CBF, Fusion.
  - Seeds: 42, 123, 456, 789, 999.
- **Rule-based reference:** evaluated on every cell.
- **Proposed cells.** All six were in the old Tier 1, so old and new results compare cell by cell. They skip the pothole scenarios, so B6 can wait.

| Cell | What it covers |
|---|---|
| 1a/stem_right | car only |
| 1b/stem_right | pedestrian only; the cell most affected by B2 |
| 2/stem_right | car and pedestrian, right turn |
| 2/stem_left | car and pedestrian, left turn across both streams |
| 2_dense/right_left | dense traffic, bar origin |
| 3/right_left | car, pedestrian and motorcycle, bar origin |

**C2. Actor-coupling ablation (must).**
- **Grid.** Soft-HJB with `--lambda_actor_kl 0` and Eikonal with `--beta_KL 0`, on 1b/stem_right and 2/stem_left, 5 seeds: 20 runs.
- The old version of this ablation is `scripts/run_job2_actor_kl_ablation.sh`.

**C3. Surrogate validation on the fixed code (must; no training).**
- On rule-based episodes of the six cells, measure the one-step and 1 s prediction error of f_a against the simulator, by agent type, against the no-motion baseline.
- Also measure the TTC sensitivity to the command.
- The bundle's `validation_scripts/collect2.py` and `analyze4.py` show the method; adapt them to the new code.

**C1+. Seeds 6–10 (optional).**
- **Grid.** Seeds 1111, 2222, 3333, 4444 and 5555 for all of C1: another 180 runs.
- **Condition.** Only if the pilot shows that C1 and C2 finish by the evening of 3 December and C1+ by 5 December.
- Decide before looking at any C1 result. If you run it, report all ten seeds.

**Do not run:**
- the intent arm (no effect before, and it doubles the cost);
- the Tier 2 sweeps, Tier 3 robustness, Tier 4 held-out evaluation and the supplementary grid;
- scenarios 1c, 1d, 4, 3_dense and 4_dense.

**Compute estimates.**

| Plan | Runs | Run-hours | One 32-vCPU machine | 8-core laptop (3 in parallel) | Cloud cost |
|---|---|---|---|---|---|
| C1 | 180 | ~360 | 26–39 h | ~5 days (too slow) | ~$40–55 |
| C2 | 20 | ~40 | 3–4 h | ~13 h | ~$5 |
| C1+ | 180 | ~360 | 26–39 h | not feasible | ~$40–55 |
| Old Tier 1 without intent (12 × 6 × 10) | 720 | ~1,440 | 4.3–6.4 days | not feasible | ~$150–220 |
| Everything, as before | ~3,000 | ~6,000 | 18–27 days | not feasible | not feasible |

Assumptions behind the table:
- About 2 h per run on 2 vCPUs, including the three-checkpoint selection and the 600-episode evaluation.
- 14 runs in parallel on a 32-vCPU machine.
- A contention factor of 1.0–1.5.
- AWS c7i.8xlarge at about $1.43/h on demand. The price was checked in October; verify it.

If only a laptop is available, rent a cloud machine for two days. That is cheaper than cutting the design below 6 cells × 5 seeds. Use spot or preemptible instances only after B21 is fixed.

**How to launch.**
- Generate one line per run (train, then eval) into `results_v2/jobs.txt`. Run them with GNU parallel:
  `parallel -j 14 --joblog results_v2/joblog.tsv < results_v2/jobs.txt`
- Alternatively, add a `v2core` tier to `experiments/pde/run_full_ablation.py` that reuses `_build_train_cmd` and `_build_eval_cmd` (320–383).
- Each job:
  1. `python experiments/pde/<script> --scenario S --ego_maneuver M --seed K --total_steps 400000 --out_dir results_v2/<tag>`
  2. `python experiments/pde/eval.py --method <method> --checkpoint results_v2/<tag>/model_<method>_S_M.pt --scenario S --ego_maneuver M --episodes 100 --seeds K+1000 K+2000 K+3000 --out_dir results_v2/<tag>`
- `<method>` is one of `drppo`, `hjb_aux`, `soft_hjb_aux`, `eikonal_aux`, `cbf_aux`, `fusion_aux`.
  - `<script>` is `train_drppo_baseline.py` for `drppo`, and `train_<method>.py` for the others.
  - `K+1000` means the number, e.g. 1042 for seed 42.
- The rule-based reference needs no checkpoint: `eval.py --method rule_based`.

---

## 12. Phase 5: results the 6-page paper needs

**Content**
1. **Main table.** Per cell and method: success, contact-collision and timeout rates.
   - Deterministic evaluation; mean over runs, with 95 % bootstrap CIs.
   - Include the rule-based row.
   - Mark significance against DRPPO: Welch tests at the run level, Holm correction within the declared family (5 methods × 6 cells, per metric).
2. **Figure.** Success rate with CIs per cell and method, or the difference from DRPPO.
3. **Ablation.** Actor KL on vs off, for Soft-HJB and Eikonal (C2).
4. **Validation.** A small table of surrogate accuracy on the fixed code, by agent type, and TTC sensitivity to the command (C3).
5. **Optional.** Learning curves, from the in-training evaluation columns or n_successes/n_episodes; never from `mean_reward` (B24).

**Analysis**
- Adapt `scripts/export_tier1_family_tables.py` to read `results_v2/`, fix B23, and implement the B26 decision.
- Keep its pseudoreplication check: n per cell must equal the number of seeds.

**State in the paper**
- SUMO 1.26.0.
- The contact-based collision definition, and the near-miss metric.
- The TTC definition.
- The shaping as it really acts (D1).
- That the recurrent model trains without backpropagation through time (D3).
- That occlusion enters as features (D7).

---

## 13. Calendar (Day 1 = Friday 27 November)

| Day | Date | Work | Gate |
|---|---|---|---|
| 1 | Fri 27 Nov | Phase 0; Phase 1 (read and explain); run the probes to reproduce the defects | Vera can explain the system (Section 5 list) |
| 2 | Sat 28 Nov | Fixes, steps 1–4 of Section 9, with tests; review in parallel | |
| 3 | Sun 29 Nov | Fixes, steps 5–7; `REVIEW_V2.md`; freeze `v2-freeze` | All in-scope Critical/High fixes pass their tests; else cut scope (Section 14) |
| 4 | Mon 30 Nov | Smoke tests; pilot; rule-based evaluation; choose seeds and cells | Pilot healthy; wall-clock estimate fits |
| 5–7 | 1–3 Dec | C1 and C2 running; C3 validation; write method and setup sections | C1 complete by the evening of 3 Dec, or stop at what has finished |
| 8–9 | 4–5 Dec | C1+ if decided on Day 4; analysis of completed runs; figures | |
| 10–12 | 6–8 Dec | Results and discussion; check every number against its CSV | |
| 13 | Wed 9 Dec | Final read; 4–6 page limit; EDAS upload | Submitted |
| 14 | Thu 10 Dec | Buffer (the conference site's deadline) | |

---

## 14. If you fall behind: cut in this order

1. **C1+.** Stay at 5 seeds.
2. **3/right_left.** Run 5 cells.
3. **E2.** Keep relaunching SUMO every episode.
4. **Polish of B7, B8 and B13.** Describe these as limitations instead.
5. **The stochastic evaluation mode.** Run 3 × 100 deterministic episodes only, halving evaluation time.

**Never cut:**
- B1, B2, B3, B9, B14, B15 and B10;
- B20, if Eikonal is reported;
- B12, if the rule-based reference is reported;
- B21, if machines can be interrupted.

---

## Appendix A. The companion bundle (`vera_handoff_bundle.zip`)

- **`HANDOFF_VERA.md`**: this file.
- **`probes/probe_env.py`.**
  - **Measures:** heading agreement, pedestrian crossing tests, π_ROW samples, pothole location, observation maxima, and the share of steps with features above 10³ and 10⁶.
  - **Usage:** `python -I probe_env.py <repo_dir> <scenario/maneuver> <n_episodes>`
- **`probes/probe_surrogate.py`.**
  - **What it does:** a numpy transcription of `BehavioralDynamics.one_step` applied to real ξ, plus ROW-penalty and top-5 checks.
  - **Measures:**
    - TTC_min identical across commands;
    - empty-slot increments;
    - the Δτ jump;
    - ROW firing;
    - exited-vehicle selection.
  - **Usage:** `python -I probe_surrogate.py <repo_dir> <scenario/maneuver> <n_episodes>`
- **`probes/results_2026-11-26/`**: the JSON outputs quoted in Section 7.
- **`validation_scripts/`.** The earlier audit's scripts, written for the pre-fix code; each takes the repository path as its first argument. Use them as references for C3 and for the collision analysis.

| Script | Use |
|---|---|
| `heading_check.py` | heading conventions |
| `collect2.py`, `analyze4.py` | surrogate prediction accuracy under both conventions |
| `dual_eval.py`, `dual_eval_gate.py`, `analyze_dual.py` | the same trajectories scored by the 2 m test and the contact test |
| `brake_probe.py` | realized acceleration per command |
| `repro_rb.py` | replaying the rule-based policy on given seeds |
| `taylor_check.py` | first-order step accuracy |
| `physpolicy_check.py` | what the Eikonal target policy recommends |
| `eval_heldout.py`, `analyze_ho.py` | held-out evaluation |
| `probe_versions.sh` | SUMO version comparison |

Before the probes, set `SUMO_HOME` and `PATH` as in Phase 0. They load `models/rule_based_policy.py` directly from its path, to avoid the torch import in `models/__init__.py`.

## Appendix B. Key constants (as found; verify)

| Quantity | Value | Where |
|---|---|---|
| Step, episode cap | dt 0.1 s, 500 steps | `env/sumo_env.py:132–133` |
| Ego body | 4.0 m × 1.8 m; SUMO position = front-bumper centre | `scenario/generator.py` vType `Car`; SUMO default width |
| Junction centre | (50, 60); netOffset (50, 60) | `scenarios/sumo_*/t.net.xml` |
| Lane lengths | stem 49.1–49.6 m, bar arms 39.1–39.6 m | `t.net.xml` |
| Sidewalk | 3 m (pedestrian scenarios); lane 0 is the sidewalk | `scenario/generator.py` |
| Reward weights | progress 1, time −0.1/s, risk −3, collision −20, pothole −5, abort −0.5, success +200, switch −0.05, ROW −2, shaping 3/m with γ_shaping 1 | `env/sumo_env.py:59–81`, `configs/reward/default.yaml` |
| PPO | lr 3e-4, γ 0.99, λ 0.95, clip 0.2, entropy 0.01, value 0.5, grad 0.5, 8 epochs, minibatch 128, n_steps 4096, GRU 256 | `config_frozen_v1.yaml` |
| Auxiliary losses | anchor 1.0, boundary 0.5, residual 0.2, distill 0.25, aux lr 1e-3, collocation 70 % real | agents and `config_frozen_v1.yaml` |
| Actor coupling | Soft-HJB and Fusion: λ_KL 0.1, τ 1.0; Eikonal: β 0.1, τ 1.0, T_max 100 | CLI defaults (class defaults differ, B21) |
| Surrogate | a_brake 5, a_abort 8, a_go 2, v_creep 1, v_max 13.89, L 2.5, d_safe 2, t_h 3 | `models/pde/dynamics.py:35–38` |
| Training seeds (old) | 42, 123, 456, 789, 999, 1111, 2222, 3333, 4444, 5555 | `config_frozen_v1.yaml` |
