"""Follow-up grids fu_a..fu_d (config_followup_v2.yaml)."""

import pytest

from experiments.pde.run_v2_grid import build_jobs


def _by(jobs, grid):
    return [j for j in jobs if j["grid"] == grid]


@pytest.fixture(scope="module")
def jobs():
    return build_jobs(["fu_a", "fu_b", "fu_c", "fu_d"], "R")


def test_counts(jobs):
    assert len(_by(jobs, "fu_a")) == 40            # 6 cells x 5 + 2 cells x 5
    assert len(_by(jobs, "fu_b")) == 30            # 2 methods x 3 cells x 5
    assert len(_by(jobs, "fu_c")) == 10            # 2 methods x 1 cell x 5
    d = _by(jobs, "fu_d")
    assert len(d) == 120                           # 8 methods x 3 cells x 5
    assert sum(j["train"] is not None for j in d) == 90


def test_priority_order(jobs):
    grids = [j["grid"] for j in jobs]
    assert grids.index("fu_d") > max(i for i, g in enumerate(grids) if g != "fu_d")


def test_fu_a_is_eikonal_with_c2_switch(jobs):
    a = _by(jobs, "fu_a")
    assert all("train_eikonal_aux.py" in j["train"][1] for j in a)
    c2 = [j for j in a if "/c2_actor_kl/" in j["out_dir"].replace("\\", "/")]
    assert len(c2) == 10 and all(j["train"][-2:] == ["--beta_KL", "0"] for j in c2)


def test_fu_b_sets_tau(jobs):
    for j in _by(jobs, "fu_b"):
        assert j["train"][-2:] == ["--tau_soft", "0.1"]
        assert "/tau01/" in j["out_dir"].replace("\\", "/")


def test_fu_c_is_1a_ablation(jobs):
    for j in _by(jobs, "fu_c"):
        assert "1a_stem_right" in j["tag"]
        assert j["train"][-2:] in (["--lambda_actor_kl", "0"], ["--beta_KL", "0"])


def test_fu_d_new_seeds_disjoint(jobs):
    seeds = {int(j["tag"].rsplit("_s", 1)[1]) for j in _by(jobs, "fu_d")}
    assert seeds == {111, 222, 333, 444, 555}
    assert not seeds & {42, 123, 456, 789, 999}
    for j in _by(jobs, "fu_d"):
        s = int(j["tag"].rsplit("_s", 1)[1])
        i = j["eval"].index("--seeds") + 1
        assert j["eval"][i:i + 3] == [str(s + 1000), str(s + 2000), str(s + 3000)]


def test_stochastic_eval_for_learned_runs_only(jobs):
    for j in jobs:
        if j["train"] is None:
            assert j["eval_sto"] is None
            continue
        sto = j["eval_sto"]
        assert sto[sto.index("--modes") + 1:sto.index("--modes") + 2] == ["stochastic"]
        assert "--save_failures" not in sto
        assert sto[sto.index("--out_dir") + 1].replace("\\", "/").startswith("R_stochastic/")
        assert sto[-2:] == ["--torch_seed", j["tag"].rsplit("_s", 1)[1]]


def test_v2_and_followup_not_mixed():
    with pytest.raises(ValueError):
        build_jobs(["c1", "fu_a"], "R")
