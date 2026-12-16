"""Run the v2 grids (config_frozen_v2.yaml: v2_core = C1, v2_actor_kl_ablation = C2)
and the follow-up grids fu_a..fu_d (config_followup_v2.yaml).

Each job is one training run followed by its evaluation (rule_based: evaluation
only). Jobs run as separate processes, --parallel at a time, each limited to one
CPU thread (TORCH_NUM_THREADS / OMP / MKL = 1) so they do not slow each other
down. Finished jobs (eval_metrics.csv present) are skipped, so the command can
be re-run after an interruption; a job that was cut off restarts from scratch.

Output: <out_root>/tier1/<cell>_<method>_s<seed>/ (C1; the folder name the
analysis package reads as the main comparison) and
<out_root>/c2_actor_kl/<cell>_<method>_nokl_s<seed>/ (C2). Follow-up grids
default to results_v2_fu/ (layout in config_followup_v2.yaml); each follow-up
job also runs the stochastic evaluation into <out_root>_stochastic/, the same
way run_v2_stochastic_eval.py does for the v2 runs.

Order: jobs are interleaved (seed, then cell, then method), so stopping early
still leaves every method and cell with the same number of seeds; within that,
the slowest methods start first.

Examples:
  python experiments/pde/run_v2_grid.py --grid c1 c2 --parallel 16
  python experiments/pde/run_v2_grid.py --grid c1 --dry_run
  python experiments/pde/run_v2_grid.py --smoke --parallel 11  # 5k steps, 5 episodes
  python experiments/pde/run_v2_grid.py --grid c1 --cells 2_stem_left --seeds 42 --out_root results_pilot
  python experiments/pde/run_v2_grid.py --grid fu_a fu_b fu_c fu_d --parallel 48
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time

import yaml

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)

from config_loader import check_config_lock, get_config  # noqa: E402
from experiments.pde.run_full_ablation import _build_eval_cmd, _build_train_cmd  # noqa: E402

# slowest first within a round (from the v1 timings in docs/HANDOFF_VERA.md)
_FOLLOWUP_CFG = os.path.join(_ROOT, "config_followup_v2.yaml")
FOLLOWUP_GRIDS = ["fu_a", "fu_b", "fu_c", "fu_d"]
_METHOD_ORDER = ["fusion_aux", "soft_hjb_aux", "eikonal_aux", "hjb_aux", "cbf_aux", "drppo", "rule_based", "rule_based_row"]


def _eval_cmd(method, scen, man, seed, out_dir, n_episodes, offsets, modes):
    cmd = _build_eval_cmd(method, scen, man, seed, out_dir, n_eval_episodes=n_episodes)
    i = cmd.index("--seeds") + 1
    j = i
    while j < len(cmd) and not cmd[j].startswith("--"):
        j += 1
    cmd[i:j] = [str(seed + o) for o in offsets]
    return cmd + ["--modes", *modes]


def _sto_cmd(eval_cmd, out_dir, seed):
    """The stochastic follow-up evaluation (as in run_v2_stochastic_eval.py)."""
    cmd = list(eval_cmd)
    if "--save_failures" in cmd:
        i = cmd.index("--save_failures")
        del cmd[i:i + 3]  # --save_failures --max_failures 5
    cmd[cmd.index("--out_dir") + 1] = out_dir
    cmd[cmd.index("--modes") + 1:] = ["stochastic"]
    return cmd + ["--torch_seed", str(seed)]


def _followup_jobs(grids, out_root, cfg, smoke):
    fu = yaml.safe_load(open(_FOLLOWUP_CFG, encoding="utf-8"))
    core, abl = cfg["v2_core"], cfg["v2_actor_kl_ablation"]
    ev = core["eval"]
    steps = 5000 if smoke else int(core["total_steps"])
    n_ep = 5 if smoke else int(ev["n_eval_episodes"])
    offsets = ev["eval_seed_offsets"][:1] if smoke else ev["eval_seed_offsets"]
    sto_root = out_root.rstrip("/\\") + "_stochastic"
    pick = (lambda x: x[:1]) if smoke else (lambda x: x)

    def job(grid, rel, m, scen, man, seed, extra=()):
        out = os.path.join(out_root, rel)
        learned = m not in ("rule_based", "rule_based_row")
        ev_cmd = _eval_cmd(m, scen, man, seed, out, n_ep, offsets, ev["modes"])
        return {
            "tag": f"{grid.upper()}_{os.path.basename(rel)}",
            "grid": grid,
            "out_dir": out,
            "train": _build_train_cmd(m, scen, man, seed, out, steps) + list(extra) if learned else None,
            "eval": ev_cmd,
            "eval_sto": _sto_cmd(ev_cmd, os.path.join(sto_root, rel), seed) if learned else None,
            "sto_dir": os.path.join(sto_root, rel) if learned else None,
        }

    groups = []
    if "fu_a" in grids:
        g, m, jobs = fu["fu_a"], fu["fu_a"]["method"], []
        for seed in pick(core["seeds"]):
            if g.get("c1"):
                for cb in pick(core["combos"]):
                    scen, man = cb["scenario"], cb["maneuver"]
                    jobs.append(job("fu_a", os.path.join("tier1", f"{scen}_{man}_{m}_s{seed}"), m, scen, man, seed))
            if g.get("c2"):
                run = next(r for r in abl["runs"] if r["method"] == m)
                for cb in pick(abl["combos"]):
                    scen, man = cb["scenario"], cb["maneuver"]
                    jobs.append(job("fu_a", os.path.join("c2_actor_kl", f"{scen}_{man}_{m}_nokl_s{seed}"),
                                    m, scen, man, seed, run["args"]))
        groups.append(jobs)
    if "fu_b" in grids:
        g, jobs = fu["fu_b"], []
        tag = "tau" + str(g["tau_soft"]).replace(".", "")
        for seed in pick(g["seeds"]):
            for cb in pick(g["combos"]):
                scen, man = cb["scenario"], cb["maneuver"]
                for m in sorted(g["methods"], key=_METHOD_ORDER.index):
                    jobs.append(job("fu_b", os.path.join(tag, f"{scen}_{man}_{m}_s{seed}"), m, scen, man, seed,
                                    ["--tau_soft", str(g["tau_soft"])]))
        groups.append(jobs)
    if "fu_c" in grids:
        g, jobs = fu["fu_c"], []
        for seed in pick(g["seeds"]):
            for cb in pick(g["combos"]):
                scen, man = cb["scenario"], cb["maneuver"]
                for run in abl["runs"]:
                    m = run["method"]
                    jobs.append(job("fu_c", os.path.join("c2_actor_kl", f"{scen}_{man}_{m}_nokl_s{seed}"),
                                    m, scen, man, seed, run["args"]))
        groups.append(jobs)
    if "fu_d" in grids:
        g, jobs = fu["fu_d"], []
        methods = list(core["methods"]) + list(core.get("reference_methods", []))
        for seed in pick(g["seeds"]):
            for cb in pick(g["combos"]):
                scen, man = cb["scenario"], cb["maneuver"]
                for m in sorted(methods, key=_METHOD_ORDER.index):
                    jobs.append(job("fu_d", os.path.join("tier1", f"{scen}_{man}_{m}_s{seed}"), m, scen, man, seed))
        groups.append(jobs)
    # priority: fu_a, fu_b, fu_c before fu_d; slowest methods first within a group
    out = []
    for jobs in groups:
        out += sorted(jobs, key=lambda j: _METHOD_ORDER.index(next(
            m for m in _METHOD_ORDER if f"_{m}_s" in j["tag"] or f"_{m}_nokl_s" in j["tag"])))
    return out


def build_jobs(grids, out_root, smoke=False):
    cfg = get_config()
    jobs = []
    if any(g in FOLLOWUP_GRIDS for g in grids):
        if any(g in ("c1", "c2") for g in grids):
            raise ValueError("run the v2 grids (c1, c2) and the follow-up grids (fu_*) separately")
        return _followup_jobs(grids, out_root, cfg, smoke)
    if "c1" in grids:
        c = cfg["v2_core"]
        steps = 5000 if smoke else int(c["total_steps"])
        ev = c["eval"]
        n_ep = 5 if smoke else int(ev["n_eval_episodes"])
        offsets = ev["eval_seed_offsets"][:1] if smoke else ev["eval_seed_offsets"]
        seeds = c["seeds"][:1] if smoke else c["seeds"]
        combos = c["combos"][1:2] if smoke else c["combos"]  # smoke: 1b/stem_right (pedestrian cell)
        methods = list(c["methods"]) + list(c.get("reference_methods", []))
        for seed in seeds:
            for cb in combos:
                scen, man = cb["scenario"], cb["maneuver"]
                for m in sorted(methods, key=_METHOD_ORDER.index):
                    out = os.path.join(out_root, "tier1", f"{scen}_{man}_{m}_s{seed}")  # "tier1": the folder analysis/ reads as the main comparison
                    jobs.append({
                        "tag": f"C1_{scen}_{man}_{m}_s{seed}",
                        "out_dir": out,
                        "train": _build_train_cmd(m, scen, man, seed, out, steps),
                        "eval": _eval_cmd(m, scen, man, seed, out, n_ep, offsets, ev["modes"]),
                    })
    if "c2" in grids:
        c = cfg["v2_actor_kl_ablation"]
        ev = cfg["v2_core"]["eval"]
        steps = 5000 if smoke else int(c["total_steps"])
        n_ep = 5 if smoke else int(ev["n_eval_episodes"])
        offsets = ev["eval_seed_offsets"][:1] if smoke else ev["eval_seed_offsets"]
        seeds = c["seeds"][:1] if smoke else c["seeds"]
        for seed in seeds:
            for cb in c["combos"]:
                scen, man = cb["scenario"], cb["maneuver"]
                for run in c["runs"]:
                    m = run["method"]
                    out = os.path.join(out_root, "c2_actor_kl", f"{scen}_{man}_{m}_nokl_s{seed}")
                    jobs.append({
                        "tag": f"C2_{scen}_{man}_{m}_nokl_s{seed}",
                        "out_dir": out,
                        "train": _build_train_cmd(m, scen, man, seed, out, steps) + list(run["args"]),
                        "eval": _eval_cmd(m, scen, man, seed, out, n_ep, offsets, ev["modes"]),
                    })
    return jobs


def _done(job):
    ok = os.path.exists(os.path.join(job["out_dir"], "eval_metrics.csv"))
    if job.get("sto_dir"):
        ok = ok and os.path.exists(os.path.join(job["sto_dir"], "eval_metrics.csv"))
    return ok


def _q(arg):
    """Quote one argument for the platform's shell (bash on Linux, cmd.exe on Windows)."""
    return subprocess.list2cmdline([arg]) if os.name == "nt" else shlex.quote(arg)


def _shell(job):
    ev = " ".join(_q(c) for c in [sys.executable] + job["eval"][1:])
    if job.get("eval_sto"):
        sto = " ".join(_q(c) for c in [sys.executable] + job["eval_sto"][1:])
        ev = f"{ev} && echo === STOCHASTIC EVAL === && {sto}"
    if job["train"] is None:
        return ev
    tr = " ".join(_q(c) for c in [sys.executable] + job["train"][1:])
    return f"{tr} && echo === EVAL === && {ev}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs="+", default=["c1", "c2"], choices=["c1", "c2"] + FOLLOWUP_GRIDS)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--out_root", default=None,
                    help="default results_v2, follow-up grids results_v2_fu (smoke: results_v2_smoke)")
    ap.add_argument("--smoke", action="store_true", help="5k steps, 5 episodes, 1 seed, 1 cell")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--cells", nargs="+", default=None, help="only these cells, e.g. 1a_stem_right 2_stem_left")
    ap.add_argument("--methods", nargs="+", default=None, help="only these methods")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="only these seeds")
    args = ap.parse_args()

    os.chdir(_ROOT)
    fu = any(g in FOLLOWUP_GRIDS for g in args.grid)
    out_root = args.out_root or ("results_v2_smoke" if args.smoke else ("results_v2_fu" if fu else "results_v2"))
    lock = check_config_lock(strict=False)
    if not lock["matches"]:
        print("WARNING: config_frozen_v2.yaml does not match config_lock.json; stop unless intended.")
    jobs = build_jobs(args.grid, out_root, smoke=args.smoke)
    if args.cells:
        jobs = [j for j in jobs if any(f"_{c}_" in f"_{j['tag'].split('_', 1)[1]}" for c in args.cells)]
    if args.methods:
        jobs = [j for j in jobs if any(f"_{m}_s" in j["tag"] or f"_{m}_nokl_s" in j["tag"] for m in args.methods)]
    if args.seeds:
        jobs = [j for j in jobs if any(j["tag"].endswith(f"_s{s}") for s in args.seeds)]
    todo = [j for j in jobs if not _done(j)]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already finished, {len(todo)} to run, "
          f"{args.parallel} at a time -> {out_root}/", flush=True)
    if args.dry_run:
        for j in todo:
            print(j["tag"], "|", _shell(j))
        return

    # PYTHONIOENCODING/PYTHONUTF8: the scripts print Greek letters; with output
    # redirected to a file, Windows otherwise uses the locale code page (e.g.
    # cp1256) and the first such print crashes the job (laptop pilot, 3 Dec).
    env = dict(os.environ, TORCH_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
               PYTHONPATH=_ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    active, ok, failed, t0 = [], 0, [], time.time()
    pending = list(todo)
    while pending or active:
        while pending and len(active) < args.parallel:
            j = pending.pop(0)
            os.makedirs(j["out_dir"], exist_ok=True)
            log = open(os.path.join(j["out_dir"], "stdout.log"), "w")
            p = subprocess.Popen(_shell(j), shell=True, stdout=log, stderr=subprocess.STDOUT, env=env)
            active.append((p, j, log, time.time()))
            print(f"[START] {j['tag']}", flush=True)
        time.sleep(5)
        still = []
        for p, j, log, ts in active:
            if p.poll() is None:
                still.append((p, j, log, ts))
                continue
            log.close()
            mins = (time.time() - ts) / 60
            if p.returncode == 0 and _done(j):
                ok += 1
                print(f"[OK]   {j['tag']} ({mins:.0f} min) | {ok + len(failed)}/{len(todo)} done, "
                      f"{(time.time() - t0) / 3600:.1f} h elapsed", flush=True)
            else:
                failed.append(j["tag"])
                print(f"[FAIL] {j['tag']} (exit {p.returncode}); see {j['out_dir']}/stdout.log", flush=True)
        active = still
    print(f"\nFinished: {ok} ok, {len(failed)} failed, {(time.time() - t0) / 3600:.1f} h", flush=True)
    for t in failed:
        print("  failed:", t)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
