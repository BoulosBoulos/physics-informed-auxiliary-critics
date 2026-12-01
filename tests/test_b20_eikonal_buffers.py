"""B20: Eikonal replay buffers built once per iteration from the ordered rollout."""

import numpy as np
import torch

from models.pde.eikonal_aux_agent import EikonalAuxAgent
from models.pde.state_builder import XI_DIM


def _rollout():
    """20 steps: success ends at 4, collision at 9, timeout at 14, success at 19."""
    n = 20
    xi = np.zeros((n, XI_DIM), dtype=np.float32)
    xi[:, 0] = np.arange(n)  # row id
    succ = np.zeros(n, bool); coll = np.zeros(n, bool); done = np.zeros(n, np.float32)
    succ[[4, 19]] = True
    coll[9] = True
    done[[4, 9, 14, 19]] = 1.0
    return {"xi_curr": xi, "success_terminal": succ, "collision_terminal": coll, "done_arr": done}


def _ids(buf):
    return [(int(s[0]), t) for s, t in buf]


def test_labels_follow_episode_boundaries():
    agent = EikonalAuxAgent(obs_dim=135)
    ex = _rollout()
    agent.update_replay_buffers(ex, torch.as_tensor(ex["xi_curr"]))
    assert _ids(agent.success_buffer) == [(4, 0.0), (19, 0.0)]
    assert _ids(agent.intermediate_buffer) == [(0, 4.0), (1, 3.0), (2, 2.0), (3, 1.0),
                                               (15, 4.0), (16, 3.0), (17, 2.0), (18, 1.0)]
    assert _ids(agent.collision_buffer) == [(r, agent.T_max) for r in range(5, 10)]
    # the timed-out episode (rows 10-14) gets no label and does not leak into the next one
    all_rows = {r for buf in (agent.success_buffer, agent.intermediate_buffer, agent.collision_buffer)
                for r, _ in _ids(buf)}
    assert not all_rows & set(range(10, 15))


def test_t_max_covers_longest_episode():
    assert EikonalAuxAgent(obs_dim=135).T_max >= 500


def test_train_step_does_not_refill_buffers():
    agent = EikonalAuxAgent(obs_dim=135)
    ex = _rollout()
    agent.update_replay_buffers(ex, torch.as_tensor(ex["xi_curr"]))
    sizes = (len(agent.success_buffer), len(agent.intermediate_buffer), len(agent.collision_buffer))
    n = 8
    obs = np.zeros((n, 135), np.float32)
    idx = np.random.permutation(20)[:n]
    mb = {k: v[idx] for k, v in ex.items()}
    agent.train_step(obs, np.zeros(n, int), np.zeros(n, np.float32), np.zeros(n, np.float32),
                     np.zeros(n, np.float32), extra=mb)
    assert (len(agent.success_buffer), len(agent.intermediate_buffer), len(agent.collision_buffer)) == sizes
