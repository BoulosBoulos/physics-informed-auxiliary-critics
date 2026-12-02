"""Right-of-way-aware rule: waits for priority vehicles closer than the HCM critical headway."""

import numpy as np

from models.rule_based_policy import (AGENT_BASE, AGENT_DIM, GO, MASK_OFFSET, PED_OFFSET, PI_ROW_OFFSET,
                                      STOP, TAU_OFFSET, TTC_OFFSET, RuleBasedROWPolicy, RuleBasedTTCPolicy)


def _obs(v=3.0, d_stop=2.0, agent=None):
    o = np.zeros(135, np.float32)
    o[0], o[6] = v, d_stop
    if agent is not None:
        b = AGENT_BASE
        o[b + MASK_OFFSET] = 1.0
        o[b + TTC_OFFSET] = 10.0          # straight-line TTC sees no conflict (the merge case)
        o[b + TAU_OFFSET] = agent["tau"]
        o[b + PI_ROW_OFFSET] = agent.get("pi_row", 0.8)
        o[b + 18 + (1 if agent.get("ped") else 0)] = 1.0
    return o


def test_hcm_values():
    assert RuleBasedROWPolicy(ego_maneuver="stem_right").t_c == 6.9
    assert RuleBasedROWPolicy(ego_maneuver="stem_left").t_c == 6.8
    assert RuleBasedROWPolicy(ego_maneuver="right_stem").t_c == 4.1
    assert RuleBasedROWPolicy(ego_maneuver="right_left").t_c is None


def test_waits_for_priority_vehicle_inside_critical_headway():
    p = RuleBasedROWPolicy(ego_maneuver="stem_right")
    assert p.get_action(_obs(agent={"tau": 5.0}))[0] == STOP
    assert RuleBasedTTCPolicy().get_action(_obs(agent={"tau": 5.0}))[0] == GO  # the v1-style failure


def test_goes_when_gap_is_long_enough_or_no_priority():
    p = RuleBasedROWPolicy(ego_maneuver="stem_right")
    assert p.get_action(_obs(agent={"tau": 8.0}))[0] == GO
    assert p.get_action(_obs(agent={"tau": 5.0, "pi_row": 0.5}))[0] == GO   # left the junction / no rule
    assert p.get_action(_obs(agent={"tau": 5.0, "pi_row": 1.0, "ped": True}))[0] == GO  # pedestrians: TTC gate


def test_decides_only_near_the_line_and_before_the_junction():
    p = RuleBasedROWPolicy(ego_maneuver="stem_left")
    far = _obs(v=10.0, d_stop=40.0, agent={"tau": 3.0})        # braking distance at 10 m/s ~ 12 m
    assert p.get_action(far)[0] == GO
    near = _obs(v=10.0, d_stop=12.0, agent={"tau": 3.0})
    assert p.get_action(near)[0] == STOP
    inside = _obs(v=5.0, d_stop=0.0, agent={"tau": 3.0})       # already committed
    assert p.get_action(inside)[0] == GO


def test_identical_to_ttc_gate_when_ego_has_priority():
    p, q = RuleBasedROWPolicy(ego_maneuver="right_left"), RuleBasedTTCPolicy()
    for tau in (0.5, 3.0, 9.0):
        o = _obs(agent={"tau": tau})
        assert p.get_action(o)[0] == q.get_action(o)[0]
