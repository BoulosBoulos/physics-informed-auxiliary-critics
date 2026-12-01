"""Measure how fast this machine runs training jobs in parallel, and project the grid.

Starts N copies of a short Fusion training run (the heaviest method) at once,
each with one PyTorch thread, for each N given, and reports the wall time.
From the best throughput it projects the wall-clock time for the v2 grid.

    python tools/bench_parallel.py                 # N = 1, 4, 8
    python tools/bench_parallel.py 1 6 10          # other values of N

Takes about 10-20 minutes. Close other programs and keep the machine plugged in.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = 8192                # two PPO iterations
RUN_STEPS = 400_000
EVAL_OVERHEAD = 1.10        # checkpoint selection + 300 evaluation episodes, about +10 %
GRID_RUNS = {"C1 + C2 (6 cells)": 200, "C1 + C2 without 3/right_left": 170}


def _env() -> dict:
    env = dict(os.environ)
    env.update(TORCH_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=REPO + os.pathsep + env.get("PYTHONPATH", ""))
    if "SUMO_HOME" not in env:
        import sumo  # eclipse-sumo
        env["SUMO_HOME"] = sumo.SUMO_HOME
    return env


def run_batch(n: int, workdir: str) -> float:
    script = os.path.join(REPO, "experiments", "pde", "train_fusion_aux.py")
    procs, logs = [], []
    t0 = time.perf_counter()
    for k in range(n):
        out = os.path.join(workdir, f"n{n}_job{k}")
        log = open(out + ".log", "w")
        logs.append(log)
        procs.append(subprocess.Popen(
            [sys.executable, script, "--scenario", "2", "--ego_maneuver", "stem_right",
             "--seed", str(100 + k), "--total_steps", str(STEPS), "--out_dir", out],
            cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    wall = time.perf_counter() - t0
    for log in logs:
        log.close()
    if any(codes):
        bad = [os.path.join(workdir, f"n{n}_job{k}.log") for k, c in enumerate(codes) if c]
        raise SystemExit(f"{len(bad)} job(s) failed; see {bad[0]}")
    return wall


def main(ns: list[int]) -> None:
    subprocess.run([sys.executable, os.path.join(REPO, "tools", "prepare_scenarios.py"), "2"],
                   cwd=REPO, env=_env(), check=True)
    workdir = tempfile.mkdtemp(prefix="bench_")
    print(f"logical CPUs: {os.cpu_count()}; output in {workdir}\n")
    best = None
    try:
        for n in ns:
            wall = run_batch(n, workdir)
            per_run_h = wall * (RUN_STEPS / STEPS) * EVAL_OVERHEAD / 3600
            runs_per_h = n / per_run_h
            print(f"N={n:2d} in parallel: {wall:6.1f} s for {STEPS} steps each "
                  f"-> one 400k run ~ {per_run_h:4.2f} h; throughput {runs_per_h:4.2f} runs/h", flush=True)
            if best is None or runs_per_h > best[1]:
                best = (n, runs_per_h, per_run_h)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    n, rate, per_run_h = best
    print(f"\nBest: N={n} in parallel ({rate:.2f} runs/h, ~{per_run_h:.2f} h per run).")
    for name, runs in GRID_RUNS.items():
        waves = math.ceil(runs / n)
        print(f"  {name}: {runs} runs -> about {waves * per_run_h:.0f} h "
              f"({waves * per_run_h / 24:.1f} days) of continuous running")


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [1, 4, 8])
