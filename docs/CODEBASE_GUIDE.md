# Codebase guide

Written with Vera during Phase 1 of `docs/HANDOFF_VERA.md`. Line numbers refer to commit `4a14919` (the code before any v2 fix). Where the old code has a known defect, the defect ID from the handoff (B1, B2, …) is given in brackets.

---

## Block 1. The task: what the ego car does, and how one episode and one step run

### 1.1 The problem in plain words

One car, the **ego**, is controlled by our learned policy. It must cross a T-intersection without hitting anyone and without waiting forever. Other road users (cars, pedestrians, motorcyclists) are controlled by the simulator, SUMO, and behave with randomly chosen styles (aggressive, timid, distracted, running, hesitant, …).

The policy does not steer. The route is fixed in advance; the policy only decides **how fast to go**, by choosing one of five commands every 0.1 s.

### 1.2 The map

```
                    y ≈ 60  (the "bar": a through road)
   left_in  ──────►                      ◄────── right_in
   ◄────── left_out        ┌──────┐      right_out ──────►
   (west arm, ~39 m)       │center│      (east arm, ~39 m)
                           └──────┘
                             ▲  │
                     stem_in │  │ stem_out
                             │  ▼
                    (the "stem", x ≈ 50, ~49 m, runs south)
```

- SUMO coordinates are in metres, x to the east and y to the north. The junction `center` is at (50, 60).
- The stem is the minor road. A car coming up the stem (`stem_in`) is heading north and must give way to the bar.
- Edge names ending in `_in` lead into the junction; `_out` lead away from it. Edges starting with `:center` are the short internal lanes inside the junction box.
- Pedestrian scenarios add sidewalks (lane 0 of each edge), crossings and four corner buildings. The buildings block the line of sight (occlusion).
- Files: `scenario/generator.py` builds the network and the route files; `scenarios/sumo_*/t.net.xml` are the built networks.

### 1.3 Scenarios and maneuvers

A **scenario** fixes who else is on the road (`scenario/generator.py:35–47`, `SCENARIO_SPEC`):

| Scenario | Other agents |
|---|---|
| 1a | a car |
| 1b | a pedestrian |
| 1c | a motorcyclist |
| 1d | a pothole only |
| 2 | car + pedestrian |
| 3 | car + pedestrian + motorcyclist |
| 4 | 3 + pothole |
| `*_dense` | an extra car and an extra pedestrian |

A **maneuver** fixes the ego's route (`env/sumo_env.py:42–49`): `stem_right`, `stem_left`, `right_left`, `right_stem`, `left_right`, `left_stem` (start arm, then exit arm). A **cell** is one scenario-maneuver pair, e.g. `1b/stem_right`.

Every episode, `scenario/behavior_sampler.py` draws each agent's route, style and departure time at random, so the same cell produces many different situations.

### 1.4 The five commands (`env/sumo_env.py:1302–1321`)

| ID | Command | What the code asks SUMO to do |
|---|---|---|
| 0 | STOP | brake at 5 m/s² |
| 1 | CREEP | move toward 1 m/s (+0.5 m/s² if slower, −1.0 m/s² if faster) |
| 2 | YIELD | brake gently at 0.5 m/s² |
| 3 | GO | accelerate at 2 m/s², up to 13.89 m/s (50 km/h) |
| 4 | ABORT | emergency brake at 8 m/s² |

The ego runs in SUMO's speed mode 0 (`sumo_env.py:710`): SUMO's own safety checks are switched off, so the ego really can drive into other agents. That is deliberate: otherwise SUMO would avoid every crash for us.

### 1.5 One episode

`reset()` (`sumo_env.py:669–757`):
1. Close and restart SUMO (673–674).
2. Draw this episode's agents, styles and timings (697), and spawn them (698).
3. Step SUMO until the ego appears (703–706), then switch off its safety checks (710).
4. Record the starting route distance to the exit, used for the shaping reward (732).
5. Build and return the first observation.

The episode then runs step by step until one of:
- **collision** → terminated;
- **success** (the ego reached its exit) → terminated;
- **500 steps** (50 s) → truncated (a timeout).

"Terminated" and "truncated" are different on purpose; Block 4 explains why it matters for learning.

### 1.6 One step (`step()`, `sumo_env.py:1338–1475`)

1. Apply the chosen command to the ego (1339), and the special pedestrian styles (1340).
2. Advance SUMO by 0.1 s (1341–1343).
3. Ask SUMO whether it saw a collision (1346).
4. Read every agent's position, speed, heading, … and build the observation vector (1347–1350).
5. Decide whether the episode ended: collision (1357–1368), success (1371–1384), timeout (1385).
6. Compute the reward for this step (1387–1444).
7. Return `(observation, reward, terminated, truncated, info)`. `info` is a dictionary of extra diagnostics that the learner does not see.

Note the order: the reward is computed **after** SUMO has moved. It rates the transition from the old state s to the new state s′ caused by the action a.

### 1.7 The reward (`sumo_env.py:1387–1444`; weights in 59–81 and `configs/reward/default.yaml`)

| Term | Value | Purpose |
|---|---|---|
| Progress | +1.0 × speed × 0.1 s | reward for moving |
| Time | −0.1 × 0.1 s | small cost for every step |
| Risk | −3 if the minimum TTC < 3 s and speed > 0.5 m/s | discourage driving into danger |
| Collision | −20 | |
| Pothole | −5 | scenarios 1d, 4 |
| ABORT comfort | −0.5 | emergency braking is unpleasant |
| Success | +200 | the main goal |
| Command switch | −0.05 | discourage flickering between commands |
| Right of way | −2 if the ego must yield, an agent with priority is within 15 m, and the ego enters the conflict zone at > 1 m/s | traffic rules |
| Shaping | +3 × (distance to exit before − distance after) | a steady signal for progress along the route |

Known problems in this block (details in the handoff, Section 7):
- [B2] "Collision" (1360–1366) is any agent within 2 m of the ego's front-bumper point, even without contact.
- [B3] "TTC" in the risk term is not a real time-to-collision.
- [B5] The right-of-way penalty never fires, because π_ROW is inverted for vehicles.
- [B7] The success test at 1375–1380 can never be met; every success is the ego being removed at the end of its route (1381–1384).
- [D1] The shaping is not "policy-invariant" as the comments at 68–80 claim.

---

## Block 2. The other road users: who they are, and how they are spawned

Files: `scenario/behavior_sampler.py` (decides), `env/sumo_env.py:416–610` `_spawn_actors` (creates them in SUMO), `env/sumo_env.py:1247–1300` `_apply_ped_behavior` (scripted pedestrian styles).

### 2.1 Decide, then create

At every `reset()`, `BehaviorSampler.sample()` (`behavior_sampler.py:324–588`) returns a `BehaviorConfig`: for each agent, its route, style, departure time and departure position. `_spawn_actors` then adds them to SUMO through TraCI (`traci.vehicle.add`, `traci.person.add`). The ego is always added first, departing at t = 0 (`sumo_env.py:418`).

### 2.2 Primary agents and "insurance" twins

An intersection is only interesting if someone is there when the ego arrives. So departure times are computed backwards from when the ego is expected at the conflict zone:

- **Primary agent** (`_compute_conflict_spawn`, 236–262): timed to reach the conflict zone within ±1.5 s of a *competent* ego (6 m/s from the stem, 10 m/s from the bar).
- **Insurance twin** (`_compute_insurance_spawn`, 264–285): timed for an ego three times slower, ±2 s. Early in training the policy is slow and hesitant; without the twin it would usually arrive after everyone had left and learn nothing about conflicts.
- **Dense variants** add a third car and a third pedestrian timed for an ego at 0.6× speed.

Cars and motorcycles take a route that crosses the ego's path 90 % of the time (`_conflicting_agent_routes`, 287–322). Pedestrians always walk along the bar sidewalk, left→right or right→left (`PED_MANEUVERS`, 30–33); the twin walks the opposite way.

### 2.3 Styles

A style is a bundle of SUMO driver parameters (`CAR_STYLE_PARAMS` 138–146, `MOTO_STYLE_PARAMS` 148–155, `PED_STYLE_PARAMS` 157–165):

| Parameter | Meaning in SUMO |
|---|---|
| `sigma` | driver imperfection: 0 = perfect, larger = random speed fluctuations |
| `tau` | desired time gap to the car in front, in seconds (a reaction-time proxy) |
| `accel`, `decel`, `max_speed` | the vehicle's capabilities |
| `jm` | probability of ignoring a foe that has priority (SUMO's `jmIgnoreFoeProb`) |

Pedestrian styles are mostly walking speeds (0.6–3.0 m/s). Two are scripted step by step from Python: `stop_midway` (stop 2–5 s near the junction) and `hesitant` (stop, creep at 30 %, then go).

### 2.4 Known and new problems in this block

- [B4] The scripted pedestrian styles test "near the junction" with absolute coordinates (`sumo_env.py:1256`), but the junction is at (50, 60), so they never trigger. They also apply only to `ped0` (1252).
- [B13] Pedestrian departure positions are measured from the wrong end of `right_out`, and the dense third pedestrian can start on top of another one.
- [B10] The sampler's RNG is unseeded during training (`behavior_sampler.py:235–236`), so a training run cannot be repeated exactly.
- [N1, new] The `jm` setting is never applied. `_spawn_actors` (`sumo_env.py:424–430`, 452–458) looks for vehicle types named `CarOther_p05`, `Motorcycle_p15`, …, but `scenario/generator.py:149–152` only defines `Car`, `CarOther` and `Motorcycle`. Every vehicle falls back to the base type, so no vehicle ever ignores right of way; "rule_violating" is just a faster car with a short time gap.
- [N2, new] In the pedestrian block, `ego_approach_speed` is overwritten with 6.0 (`behavior_sampler.py:450`), and the motorcycle block below reuses it (528, 564). In bar-origin cells with pedestrians and motorcycles (3/right_left is in the core grid), the motorcycles are timed for an ego at 6 m/s instead of 10 m/s.

---

## Block 3. What the policy sees: the 135-number observation

Files: `env/sumo_env.py` `_get_ego` (803–815), `_get_agents` (830–932), `_get_geom_vis` (968–1101), `_get_raw_obs` (1103–1123), `_augment_state` (1211–1228); `state/builder.py` (all of it).

### 3.1 Partial observability (the "PO" in POMDP)

A **POMDP** (partially observable Markov decision process) is an RL problem in which the agent does not see the whole state of the world. Here the policy does not see other agents' styles, intentions or future routes, sees at most 5 agents, and gets a crude visibility score for agents behind buildings. One snapshot is therefore not enough to tell, for example, a pedestrian about to stop from one about to keep walking. That is why the policy has memory, a GRU (Block 5), which summarizes what it has seen so far.

### 3.2 Pipeline

1. `_get_raw_obs` asks SUMO for the ego (`_get_ego`), every other agent (`_get_agents`), and geometry and visibility (`_get_geom_vis`). The result is a dictionary of physical quantities in SUMO's absolute coordinates.
2. `StateBuilder.build` turns that into a flat vector of 134 numbers.
3. `_augment_state` appends the pothole distance (100 m when there is no pothole), giving 135.

### 3.3 Layout

| Indices | Block | Contents |
|---|---|---|
| 0–5 | ego | v, a, ψ̇, ψ (heading), Δa (change in acceleration since the last step), Δψ̇ |
| 6–17 | geometry | d_stop, d_cz, d_exit, κ (curvature), e_y (lateral offset), e_ψ (heading error to lane), w_lane (always 3.5), g_turn (always [0,0,1]), ρ (ego priority, ego must yield; fixed per maneuver) |
| 18–23 | visibility | α_cz (share of 20 random points on the bar visible past the buildings), α_cross (= α_cz), d_occ, dt_seen, σ_percep, n_occ |
| 24–133 | 5 agents × 22 | see below; empty slots are all zeros, including the mask |
| 134 | pothole | d_pothole |

Per agent (`builder.py:149–155`):

| # | Feature | Meaning |
|---|---|---|
| 0–1 | Δx, Δy | position relative to the ego, rotated into the ego frame (x = forward, y = left) |
| 2–3 | Δv_x, Δv_y | relative velocity, ego frame |
| 4 | Δψ | heading difference |
| 5–6 | v, a | the agent's speed and acceleration (pedestrians: a = 0) |
| 7–8 | d_cz, d_exit | the agent's distance to the conflict zone and to its exit |
| 9–10 | τ, Δτ | τ = d_cz / v, its time to reach the conflict zone; Δτ = τ_agent − τ_ego (who gets there first) |
| 11–13 | t_cpa, d_cpa, TTC | closest point of approach (below) |
| 14 | χ | "crosses the junction" |
| 15 | π_ROW | does the agent have right of way (1.0 = yes) |
| 16 | ν | line-of-sight score (0.05 behind a building) |
| 17 | σ | "uncertainty" = distance / 50 |
| 18–20 | type | one-hot: vehicle, pedestrian, motorcycle |
| 21 | mask | 1 = slot holds a real agent, 0 = empty |

### 3.4 Ego frame and closest point of approach

**Ego frame.** Relative positions and velocities are rotated by −ψ_ego (`builder.py:114, 130, 132`), so "ahead" is always +x, whatever direction the ego drives. That only works if ψ is correct (B1).

**Closest point of approach (CPA).** Assume both keep their current velocities. With relative position Δp and relative velocity Δv, the distance at time t is ‖Δp + Δv·t‖. It is smallest at t_cpa = −(Δp·Δv)/‖Δv‖², clipped here to [0, 3] s (138–141). d_cpa is the distance at that moment (142–143): the predicted miss distance.

### 3.5 Which 5 agents (`builder.py:101–112`)

All agents are sorted by τ (soonest at the conflict zone first), then by distance, and the first 5 are kept.

### 3.6 A real example, and what is wrong with it

Scenario 1b/stem_right, seed 5001, ego driving north up the stem at 1 m/s (step 60; script `show_obs.py`, kept outside the repository):

| Index | Feature | Value | Should be |
|---|---|---|---|
| 3 | ψ_ego | 0 (= east) | π/2 (north) [B1] |
| 11 | e_ψ | −1.571 | ≈ 0: the ego is aligned with its lane [B1] |
| 24–25 | ped Δx, Δy | −22.0, 33.8 ("22 m behind, 34 m to the left") | +33.8, +22.0 ("34 m ahead, 22 m to the left") [B1] |
| 31 | ped d_cz | 27.8 | its distance to the crossing; 27.8 is \|x\| − 5, the distance from the west edge of the map [B4] |
| 39 | ped π_ROW | 0.5 | 0.5 is right here, but it can never become 1.0 [B4] |
| 53 | 2nd ped d_cz | 77.4 | ≈ 30 m [B4] |

Other defects in this block:
- [B3] TTC (144) = max(d_cpa − 2, 0) / ‖Δv‖, i.e. miss distance divided by closing speed, not a time to collision. It is 0 for every agent on a collision course however far away it is.
- [B9] τ and Δτ divide by max(v, 10⁻⁶): any agent standing still gives ~10⁷–10⁸. Nothing is scaled before the network.
- [B8] Vehicles on an `_out` edge get d_cz = 0 (`sumo_env.py:824–826`), hence τ = 0, and are ranked first though they have already left.
- [B5] π_ROW for vehicles (`sumo_env.py:863–865`) is inverted and flips as the ego enters the junction.
- [B7] d_stop, d_cz and d_exit use nominal 60/50 m arm lengths, and d_exit saw-tooths through the junction (`sumo_env.py:977–995`).
- [D7] Agents behind buildings are still observed exactly; ν only adds a number.
- [D8] dt_seen is the time since the earliest current agent appeared; g_turn and w_lane are constant; α_cz is a 20-sample Monte Carlo estimate, noisy at every step.
- [N4, new] χ is always 1: every route has an `_in` and an `_out` edge (`generator.py:78–…`), and pedestrians are hard-coded to 1.0 (`sumo_env.py:930`). A constant feature, harmless but useless.

---

## Block 4. How the policy learns: PPO and GAE

Files: `models/drppo.py` (network and PPO update), `experiments/pde/collect_rollouts.py` (data collection and GAE), the loop in each `experiments/pde/train_*.py` (e.g. `train_hjb_aux.py:198–230`). Hyperparameters: `config_frozen_v1.yaml:20–29`.

### 4.1 The network (`drppo.py:17–64`)

```
135 numbers ──► GRU (128 memory units) ──► h ──┬──► actor:  5 scores → probabilities of STOP…ABORT
                     ▲          │              └──► critic: 1 number V(s), "how good is this situation"
                     └─ hidden ◄┘   (memory carried to the next step)
```

In PyTorch, `nn.GRU` is the recurrent layer and `nn.Linear` a plain weighted sum. The actor's five scores ("logits") become probabilities through a softmax, and an action is sampled from them (`Categorical`, 38–40). In evaluation the most likely action is taken (`deterministic=True`, 139–140).

### 4.2 Value, return, advantage

- **Return** G_t: the reward from step t on, discounted: r_t + γ r_{t+1} + γ² r_{t+2} + …, with γ = 0.99. A reward 100 steps (10 s) later counts about a third (0.99¹⁰⁰ ≈ 0.37).
- **Value** V(s): the critic's prediction of the return from state s.
- **Advantage** A_t: how much better the action at t turned out than the critic expected. Positive → make that action more likely in that situation; negative → less likely.

### 4.3 GAE (`collect_rollouts.py:190–222`)

- **TD error** (one-step surprise): δ_t = r_t + γ V(s_{t+1}) − V(s_t).
- **GAE:** A_t = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + …, with λ = 0.95, computed backwards in one pass (192–218).
- λ trades bias for noise: λ = 0 trusts the critic after one step (steady but biased while the critic is poor); λ = 1 uses the actual rewards to the end of the episode (unbiased but noisy).
- **End of episode** (204–212): after a crash or a success (terminated), the future is worth 0. After a timeout (truncated), the world would have continued, so V(s_{t+1}) is used: "bootstrapping" (126–131). The same applies to an episode cut off by the end of the 4096-step rollout (182–188).
- Return targets for the critic = A + V (219). Advantages are then normalized to mean 0 and standard deviation 1 over the rollout (220–222).

### 4.4 The PPO update (`drppo.py:146–188`; loop in `train_hjb_aux.py:209–227`)

1. Collect 4096 steps with the current policy (several episodes).
2. Compute advantages and return targets.
3. Eight times: shuffle the steps and update on minibatches of 128 (256 gradient steps per iteration).

Loss per minibatch: `actor_loss + 0.01 · entropy_loss + 0.5 · value_loss` (177).
- **Actor, clipped** (170–173): ratio = π_new(a|s) / π_old(a|s). The objective uses min(ratio · A, clip(ratio, 0.8, 1.2) · A), so one batch of data cannot push the probability of an action more than about 20 % away from the policy that collected it.
- **Value** (175): squared error between V and the return target.
- **Entropy bonus** (174): rewards keeping some randomness, so the policy keeps exploring.
- Gradients are clipped to norm 0.5 (180); Adam with learning rate 3·10⁻⁴.

### 4.5 Problems and notes in this block

- [D3] Recurrent PPO with sequence length 1: each training step feeds one observation together with the hidden state stored during collection (`drppo.py:43–55`, `train_hjb_aux.py:218`). No gradient flows back through time, so the GRU is never directly trained to remember; and the stored hidden states were produced by the older network and go stale over 8 epochs. Describe the model accurately in the paper.
- [D2] Returns are of order 10² and not normalized; the critic and the actor share the GRU, so value gradients may dominate it.
- Checked and correct (handoff 7.9, re-checked here): terminal vs truncated handling in GAE; hidden reset at every episode (27, 171).
- [B24] The logged `mean_reward` (e.g. `train_hjb_aux.py:238`) is Σ of return targets / number of episodes, not the mean episode reward. It feeds the training curves and, through [B25], the `final_mean_reward` table column.

---

## Block 5. The physics-informed auxiliary critics

Files: `models/pde/state_builder.py` (ξ), `dynamics.py` (f_a), `local_reward.py`, `residuals.py`, `collocation.py`, `*_aux_critic.py` (networks), `*_aux_agent.py` (training), `experiments/pde/train_*.py`.

### 5.1 Two critics

| | V (PPO critic) | U (auxiliary, "physics" critic) |
|---|---|---|
| Network | value head on the GRU (`models/drppo.py`) | separate MLP, 2 × 256 tanh (`models/pde/hjb_aux_critic.py`) |
| Input | 135-number observation plus memory | ξ, 79 numbers, no memory |
| Estimates | expected discounted return | the same (Eikonal: T, time to reach the exit, in steps) |
| Trained by | fitting GAE return targets | fitting returns **and** satisfying a PDE |

∇U ("slope of U") = how U changes when each of the 79 coordinates of ξ is nudged; computed by autograd (`residuals.py:20–27`).

### 5.2 The reduced state ξ (`state_builder.py`)

| Index | Contents |
|---|---|
| 0–7 | v, a, ψ̇, d_stop, d_cz, d_exit, κ, TTC_min |
| 8–11 | α_cz, α_cross, d_occ, dt_seen |
| 12–77 | 3 agents × the same 22 features as the observation |
| 78 | d_pothole |

Raw units, no scaling [B9].

### 5.3 The surrogate dynamics f_a (`dynamics.py:62–146`)

A hand-written model of ξ after 0.1 s under action a: the ego's speed changes by the action's nominal acceleration, distances shrink by the distance travelled, agents' relative positions move by their relative velocity, and τ, Δτ, CPA and TTC are recomputed.

### 5.4 The equations (`residuals.py`)

- **HJB (hard).** Bellman's rule for one step: U(ξ) = max_a [r(ξ,a) + γ U(f_a(ξ))]. With the first-order approximation U(f_a(ξ)) ≈ U(ξ) + ∇U·Δξ_a and ln γ ≈ −(1 − γ), the residual is ρ = U(ξ) ln γ + max_a [r_a + γ ∇U·Δξ_a] (76–90).
- **Soft-HJB.** The max is replaced by τ·logsumexp(·/τ), τ = 0.1 (93–108); softmax(q_a/τ) is the implied action distribution (111–120).
- **Eikonal.** ρ = ‖∇T‖² − c(ξ)², with c = 1 / v_eff and v_eff the best "safe" next-step speed, scaled by visibility (123–189). T is a time-of-arrival field, like a wavefront.
- **CBF.** h = U + 10; ρ = ReLU(−max_a [∇U·f_a-drift + α h]): from every state, some action must keep h from decreasing too fast (219–266).
- **Fusion.** Soft-HJB critic + CBF critic, combined (`fusion_aux_agent.py`).

ρ = 0 means U is consistent with itself under f_a and the reward formula, not that U is correct. The check needs no real transitions, so it can be applied at imagined states.

### 5.5 Training U (`hjb_aux_agent.py:141–178`)

| Loss | Asks | Weight |
|---|---|---|
| Anchor | U(ξ) ≈ GAE return targets | 1.0 |
| Residual | ρ² ≈ 0 on collocation points: 70 % real states, 30 % jittered copies with derived features recomputed (`collocation.py`) | 0.2 |
| Boundary | U = +200 at the state before a success, −20 before a collision | 0.5 |

U has its own Adam optimizer (lr 10⁻³) and is updated once per PPO minibatch.

### 5.6 How U reaches the policy

| Method | U means | Critic channel: V ← U (MSE, 0.25) | Actor channel: KL to physics-preferred actions |
|---|---|---|---|
| HJB | return | yes | no |
| CBF | safety barrier (via U) | yes | no |
| Soft-HJB | return | yes | yes: KL(π_soft ‖ π_θ), weight 0.1 (`soft_hjb_aux_agent.py:194–209`) |
| Eikonal | time to exit | yes | yes: π_eik = softmax((T(ξ) − T(f_a(ξ)))/τ) (`eikonal_aux_agent.py`) |
| Fusion | Soft-HJB + CBF | yes | yes |

"Distillation" = training one network to copy another's outputs. KL = a measure of how different two probability distributions are (0 = identical).

Why HJB and CBF matched PPO in v1 [D4]: the anchor (1.0) makes U ≈ the same return targets as V; the residual (0.2) is weak and corrupted (B9, B14); distilling V toward a near-copy of itself changes nothing; and with no actor channel the policy only feels U through V.

### 5.7 Problems in this block

- [B14] f_a keeps the relative velocity fixed (`dynamics.py:110–111`), so predicted TTC/CPA are the same for all five actions. The physics critic sees that GO reaches the exit sooner, never that it is more dangerous.
- [B9, B16] Raw ξ (τ up to ~10⁸) into tanh layers; Δτ jumps by ~10⁷ between STOP and GO for a stopped ego.
- [B15] Empty agent slots get d_cpa = 0.001 and TTC = −48.75 in f_a(ξ) and in collocation: phantom agents.
- [B17–B19] CREEP mismatch, smooth clamp below 0, TTC_min over all agents at ξ but 3 at f_a(ξ).
- [B20] Eikonal replay buffers built from shuffled minibatches as if chronological.
- [D4, D5, D6] Anchor dominates; the Eikonal norm mixes units; CBF "safe" means U > −10.

---

## File classification

Filled in as the walkthrough proceeds. Classes: **core** (read in full), **support**, **legacy**, **verification artifact**.

| File | Class | Role |
|---|---|---|
| `env/sumo_env.py` | core | the environment: reset, step, observation, reward |
| `scenario/generator.py` | core | builds the network and route files |
| `scenario/behavior_sampler.py` | core | draws agents, routes, styles and timings per episode |
| `state/builder.py` | core | raw SUMO quantities → 134-number vector |
| `models/drppo.py` | core | GRU actor-critic and the PPO update (the baseline) |
| `experiments/pde/collect_rollouts.py` | core | rollouts, GAE, truncation bootstrapping, ξ arrays |
| `experiments/pde/train_*.py` | core | one training script per method; shared loop structure |
| `models/pde/state_builder.py`, `dynamics.py`, `residuals.py`, `collocation.py`, `local_reward.py` | core | ξ, f_a, PDE residuals, collocation points, reward model |
| `models/pde/*_aux_critic.py` | core | auxiliary critic networks (MLPs) |
| `models/pde/*_aux_agent.py` | core | per-method training: PPO + auxiliary losses + distillation |
