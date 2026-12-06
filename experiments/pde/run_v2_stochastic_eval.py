"""Stochastic-mode evaluation of the trained v2 runs (follow-up analysis).

Re-evaluates every learned C1 and C2 run with the same checkpoint, cell and
evaluation seeds (train seed + 1000/2000/3000, 100 episodes each) as the primary
deterministic evaluation, but samples actions from the policy instead of taking
the most likely one. torch's RNG is seeded with the train seed, so the sampling
is reproducible. Rule-based references are deterministic and are not re-run.

Results go to a separate tree so the primary evaluation is never touched:
  <out_root>/tier1/<cell>_<method>_s<seed>/eval_metrics.csv
  <out_root>/c2_actor_kl/<cell>_<method>_nokl_s<seed>/eval_metrics.csv
Finished jobs (eval_metrics.csv with 300 episodes) are skipped.

Example (from the repository root):
  python experiments/pde/run_v2_stochastic_eval.py --parallel 8
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, _ROOT)

from experiments.pde.run_v2_grid import build_jobs  # noqa: E402


def _done(out_dir):
    p = os.path.join(out_dir, "eval_metrics.csv")
    if not os.path.isfile(p):
        return False
    with open(p, encoding="utf-8") as f:
        return sum(1 for _ in f) == 301


def stochastic_jobs(results_root, out_root):
    jobs = []
    for j in build_jobs(["c1", "c2"], results_root):
        if j["train"] is None:  # rule-based: deterministic anyway
            continue
        cmd = list(j["eval"])
        i = cmd.index("--save_failures")  # no failure trajectories needed here
        del cmd[i:i + 3]                   # --save_failures --max_failures 5
        rel = os.path.relpath(j["out_dir"], results_root)
        out_dir = os.path.join(out_root, rel)
        cmd[cmd.index("--out_dir") + 1] = out_dir
        cmd[cmd.index("--modes") + 1:] = ["stochastic"]
        seed = int(j["tag"].rsplit("_s", 1)[1])
        cmd += ["--torch_seed", str(seed)]
        cmd[0] = sys.executable
        jobs.append({"tag": j["tag"], "out_dir": out_dir, "cmd": cmd, "src": j["out_dir"]})
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", default="results_v2")
    ap.add_argument("--out_root", default="results_v2_stochastic")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    jobs = stochastic_jobs(args.results_root, args.out_root)
    missing = [j["tag"] for j in jobs if not os.path.isfile(j["cmd"][j["cmd"].index("--checkpoint") + 1])]
    if missing:
        sys.exit(f"missing checkpoints for {len(missing)} runs, e.g. {missing[:3]}")
    todo = [j for j in jobs if not _done(j["out_dir"])]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already finished, {len(todo)} to run, "
          f"{args.parallel} at a time -> {args.out_root}/", flush=True)
    if args.dry_run:
        for j in todo[:3]:
            print(j["tag"], "|", " ".join(j["cmd"]))
        return

    env = dict(os.environ, TORCH_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
               PYTHONPATH=_ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    active, ok, failed, t0 = [], 0, [], time.time()
    pending = list(todo)
    while pending or active:
        while pending and len(active) < args.parallel:
            j = pending.pop(0)
            os.makedirs(j["out_dir"], exist_ok=True)
            p_metrics = os.path.join(j["out_dir"], "eval_metrics.csv")
            if os.path.exists(p_metrics):  # partial file from an interrupted run: start clean
                os.remove(p_metrics)
            log = open(os.path.join(j["out_dir"], "stdout.log"), "w")
            p = subprocess.Popen(j["cmd"], cwd=_ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            active.append((p, j, log, time.time()))
        time.sleep(3)
        still = []
        for p, j, log, ts in active:
            if p.poll() is None:
                still.append((p, j, log, ts))
                continue
            log.close()
            if p.returncode == 0 and _done(j["out_dir"]):
                ok += 1
                print(f"[OK]   {j['tag']} ({(time.time() - ts) / 60:.0f} min) | {ok + len(failed)}/{len(todo)} done, "
                      f"{(time.time() - t0) / 3600:.2f} h", flush=True)
            else:
                failed.append(j["tag"])
                print(f"[FAIL] {j['tag']} (exit {p.returncode}); see {j['out_dir']}/stdout.log", flush=True)
        active = still
    print(f"\nFinished: {ok} ok, {len(failed)} failed, {(time.time() - t0) / 3600:.2f} h", flush=True)
    for t in failed:
        print("  failed:", t)


if __name__ == "__main__":
    main()
