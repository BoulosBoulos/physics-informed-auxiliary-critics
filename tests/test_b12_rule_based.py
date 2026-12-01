"""B12: the rule-based reference is a pure TTC gate that includes TTC = 0."""

import numpy as np
import pytest

from models.rule_based_policy import AGENT_BASE, AGENT_DIM, GO, MASK_OFFSET, STOP, TTC_OFFSET, RuleBasedTTCPolicy


def make_obs(agents, d_cz=20.0):
    """agents: list of (slot, ttc, mask)."""
    obs = np.zeros(135, dtype=np.float32)
    obs[7] = d_cz
    for slot, ttc, mask in agents:
        base = AGENT_BASE + slot * AGENT_DIM
        obs[base + TTC_OFFSET] = ttc
        obs[base + MASK_OFFSET] = mask
    return obs


def act(obs):
    return RuleBasedTTCPolicy().get_action(obs)[0]


def test_no_agents_go():
    assert act(make_obs([])) == GO


@pytest.mark.parametrize("ttc", [0.0, 0.005, 1.0, 2.99])
def test_agent_below_threshold_stops(ttc):
    # TTC = 0 (already within the safety radius) was ignored in v1
    assert act(make_obs([(0, ttc, 1.0)])) == STOP


@pytest.mark.parametrize("ttc", [3.0, 5.0, 10.0])
def test_agent_at_or_above_threshold_goes(ttc):
    assert act(make_obs([(0, ttc, 1.0)])) == GO


def test_masked_slot_ignored():
    # an empty slot has all zeros, including TTC = 0; it must not trigger STOP
    assert act(make_obs([(1, 0.0, 0.0)])) == GO


def test_any_slot_counts():
    assert act(make_obs([(0, 9.0, 1.0), (4, 1.5, 1.0)])) == STOP


@pytest.mark.parametrize("d_cz", [0.0, 3.0, 50.0])
def test_no_dependence_on_distance(d_cz):
    assert act(make_obs([], d_cz=d_cz)) == GO
    assert act(make_obs([(2, 2.0, 1.0)], d_cz=d_cz)) == STOP


def test_min_ttc():
    pol = RuleBasedTTCPolicy()
    assert pol.min_ttc(make_obs([])) == 10.0
    assert pol.min_ttc(make_obs([(0, 4.0, 1.0), (3, 2.5, 1.0), (1, 0.0, 0.0)])) == 2.5


def test_short_obs_stops():
    assert act(np.zeros(10)) == STOP
