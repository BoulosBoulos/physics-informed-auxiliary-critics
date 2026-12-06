"""Follow-up stochastic evaluation: same checkpoints and seeds, separate output tree."""
import os

from experiments.pde.run_v2_grid import build_jobs
from experiments.pde.run_v2_stochastic_eval import stochastic_jobs


def test_jobs_match_primary_evaluation(tmp_path):
    res, out = str(tmp_path / "results_v2"), str(tmp_path / "stoch")
    primary = {j["tag"]: j for j in build_jobs(["c1", "c2"], res) if j["train"] is not None}
    jobs = stochastic_jobs(res, out)
    assert len(jobs) == len(primary) == 200
    for j in jobs:
        p, c = primary[j["tag"]]["eval"], j["cmd"]
        for flag in ("--method", "--checkpoint", "--scenario", "--ego_maneuver", "--episodes"):
            assert c[c.index(flag) + 1] == p[p.index(flag) + 1]
        seeds = lambda cmd: cmd[cmd.index("--seeds") + 1:cmd.index("--seeds") + 4]
        assert seeds(c) == seeds(p)
        assert c[c.index("--modes") + 1:c.index("--modes") + 2] == ["stochastic"]
        assert c[c.index("--torch_seed") + 1] == j["tag"].rsplit("_s", 1)[1]
        assert os.path.commonpath([c[c.index("--out_dir") + 1], out]) == out
        assert "--save_failures" not in c
