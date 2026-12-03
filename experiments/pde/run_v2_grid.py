"""Run the v2 grids (config_frozen_v2.yaml: v2_core = C1, v2_actor_kl_ablation = C2).

Each job is one training run followed by its evaluation (rule_based: evaluation
only). Jobs run as separate processes, --parallel at a time, each limited to one
CPU thread (TORCH_NUM_THREADS / OMP / MKL = 1) so they do not slow each other
down. Finished jobs (eval_metrics.csv present) are skipped, so the command can
be re-run after an interruption; a job that was cut off restarts from scratch.

Output: <out_root>/tier1/<cell>_<method>_s<seed>/ (C1; the folder name the
analysis package reads as the main comparison) and
<out_root>/c2_actor_kl/<cell>_<method>_nokl_s<seed>/ (C2).

Order: jobs are interleaved (seed, then cell, then method), so stopping early
still leaves every method and cell with the same number of seeds; within that,
the slowest methods start first.

Examples:
  python experiments/pde/run_v2_grid.py --grid c1 c2 --parallel 16
  python experiments/pde/run_v2_grid.py --grid c1 --dry_run
  python experiments/pde/run_v2_grid.py --smoke --parallel 11  # 5k steps, 5 episodes
  python experiments/pde/run_v2_grid.py --grid c1 --cells 2_stem_left --seeds 42 --out_root results_pilot
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)

from config_loader import check_config_lock, get_config  # noqa: E402
from experiments.pde.run_full_ablation import _build_eval_cmd, _build_train_cmd  # noqa: E402

# slowest first within a round (from the v1 timings in docs/HANDOFF_VERA.md)
_METHOD_ORDER = ["fusion_aux", "soft_hjb_aux", "eikonal_aux", "hjb_aux", "cbf_aux", "drppo", "rule_based", "rule_based_row"]


def _eval_cmd(method, scen, man, seed, out_dir, n_episodes, offsets, modes):
    cmd = _build_eval_cmd(method, scen, man, seed, out_dir, n_eval_episodes=n_episodes)
    i = cmd.index("--seeds") + 1
    j = i
    while j < len(cmd) and not cmd[j].startswith("--"):
        j += 1
    cmd[i:j] = [str(seed + o) for o in offsets]
    return cmd + ["--modes", *modes]


def build_jobs(grids, out_root, smoke=False):
    cfg = get_config()
    jobs = []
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
    return os.path.exists(os.path.join(job["out_dir"], "eval_metrics.csv"))


def _q(arg):
    """Quote one argument for the platform's shell (bash on Linux, cmd.exe on Windows)."""
    return subprocess.list2cmdline([arg]) if os.name == "nt" else shlex.quote(arg)


def _shell(job):
    ev = " ".join(_q(c) for c in [sys.executable] + job["eval"][1:])
    if job["train"] is None:
        return ev
    tr = " ".join(_q(c) for c in [sys.executable] + job["train"][1:])
    return f"{tr} && echo === EVAL === && {ev}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", nargs="+", default=["c1", "c2"], choices=["c1", "c2"])
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--out_root", default=None, help="default results_v2 (smoke: results_v2_smoke)")
    ap.add_argument("--smoke", action="store_true", help="5k steps, 5 episodes, 1 seed, 1 cell")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--cells", nargs="+", default=None, help="only these cells, e.g. 1a_stem_right 2_stem_left")
    ap.add_argument("--methods", nargs="+", default=None, help="only these methods")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="only these seeds")
    args = ap.parse_args()

    os.chdir(_ROOT)
    out_root = args.out_root or ("results_v2_smoke" if args.smoke else "results_v2")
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
