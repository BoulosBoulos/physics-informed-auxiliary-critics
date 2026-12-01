# Validation scripts from the earlier audit

These scripts were written for the pre-fix code (commit `68aaf06`, identical code at `4a14919`). They produced the "audit" numbers quoted in `HANDOFF_VERA.md`.
- Each takes the repository path as its first argument; the usage line is at the top of each file.
- After the fixes, they need adapting. In particular, several replicate the old heading convention or the old 2 m test on purpose, in order to compare it with the corrected version.

| Script | What it measures |
|---|---|
| `heading_check.py` | Agreement between each agent's actual displacement and the code's direction vector, under the implemented and the corrected heading conventions |
| `collect2.py` | Collects transitions with the reduced state built two ways (implemented heading, corrected heading); input to `analyze4.py` |
| `analyze4.py` | Surrogate accuracy: one-step and 1 s position error vs a no-motion baseline, TTC error, false-safe and false-alarm rates, per cell and per agent type |
| `brake_probe.py` | Realized one-step acceleration for each scripted command |
| `repro_rb.py` | Replays the rule-based policy on given seeds, prints outcome and length (used to identify the SUMO version that reproduces the cluster runs) |
| `probe_versions.sh` | Runs `repro_rb.py` under several SUMO releases. Its paths are hard-coded from the audit machine; edit them before use |
| `dual_eval.py`, `dual_eval_gate.py`, `analyze_dual.py` | Score the same trajectories with the 2 m proximity test and a body-contact test (ego body inflated by 0.3 m, separating-axis test for vehicles, plus SUMO-reported collisions). The `_gate` variant adds two rule-based drivers: `rbfix` counts collision-course agents, and `rbfixh` also recomputes TTC under the corrected heading |
| `taylor_check.py` | Accuracy of the first-order step ∇U·Δξ against the exact difference U(ξ′) − U(ξ), on trained critics |
| `physpolicy_check.py` | What the Eikonal actor-alignment target recommends in conflict states |
| `eval_heldout.py`, `analyze_ho.py` | Evaluation of trained checkpoints on a cell they were not trained on |
| `*.txt`, `per_cell_126.csv` | Saved outputs of the runs above |
