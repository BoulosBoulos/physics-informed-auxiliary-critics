"""Rule-based TTC-gate reference policy.

Rule (v2, B12):
    STOP (action 0) if any tracked agent (mask = 1) has TTC < ttc_threshold;
    otherwise GO (action 3).

TTC is the observation's per-agent time to collision (state/ttc.py, B3): the
time until the agent enters the ego's 2 m safety radius, 0 if it is already
inside, 10 s if it never enters. Agents with TTC = 0 are the most dangerous
and are included (v1 discarded TTC <= 0.01, i.e. exactly the agents on a
collision course).

v1 also had a "far zone" test on d_cz whose two branches both returned GO; it
was removed, so the policy is a pure TTC gate.

Reads the raw observation: TTC in seconds at obs[24 + 22*i + 13] and the mask
at obs[24 + 22*i + 21] for agent slots i = 0..4. No learning, no checkpoint,
fully deterministic.
"""

import numpy as np

AGENT_BASE = 24
AGENT_DIM = 22
N_AGENTS = 5
TTC_OFFSET = 13
MASK_OFFSET = 21

STOP, GO = 0, 3


class RuleBasedTTCPolicy:
    """TTC-gate rule-based policy for the T-intersection."""

    def __init__(self, obs_dim=135, ttc_threshold=3.0, device="cpu"):
        self.obs_dim = obs_dim
        self.ttc_threshold = ttc_threshold
        self.device = device

    def reset_hidden(self):
        """No hidden state; no-op for API compatibility."""
        pass

    def min_ttc(self, obs) -> float:
        """Smallest TTC among tracked agents (10.0 if none)."""
        obs_arr = np.asarray(obs, dtype=np.float32).flatten()
        ttc_min = 10.0
        for i in range(N_AGENTS):
            base = AGENT_BASE + i * AGENT_DIM
            if base + MASK_OFFSET >= len(obs_arr):
                break
            if float(obs_arr[base + MASK_OFFSET]) >= 0.5:
                ttc_min = min(ttc_min, float(obs_arr[base + TTC_OFFSET]))
        return ttc_min

    def get_action(self, obs, deterministic=True):
        """Return (action, log_prob, value, hidden)."""
        obs_arr = np.asarray(obs, dtype=np.float32).flatten()
        if len(obs_arr) < AGENT_BASE:
            return STOP, 0.0, 0.0, None
        action = STOP if self.min_ttc(obs_arr) < self.ttc_threshold else GO
        return action, 0.0, 0.0, None

    def save(self, path):
        """Write the rule's parameters; the policy has no weights."""
        import json
        meta_path = path if path.endswith(".json") else path + ".rule_meta.json"
        with open(meta_path, "w") as f:
            json.dump({"policy_type": "rule_based_ttc_gate",
                       "rule": "STOP if any tracked agent has TTC < ttc_threshold, else GO",
                       "ttc_threshold": self.ttc_threshold}, f)

    def load(self, path):
        """No-op for compatibility."""
        pass


# ─── Right-of-way-aware rule (v2 reference, decided by Vera 2 Dec 2026) ─────
#
# Critical headways t_c: Highway Capacity Manual 2010 (Transportation Research
# Board), Chapter 19, two-way stop-controlled intersections, base critical
# headways for a four-lane major street (the main road here has two driving
# lanes per direction): right turn from the minor street 6.9 s, left turn from
# the minor street 7.5 s minus the 0.7 s adjustment for a three-leg
# intersection (t_3LT) = 6.8 s, left turn from the major street 4.1 s.
# Heavy-vehicle and grade adjustments are 0 (no heavy vehicles, flat network).
CRITICAL_HEADWAY_S = {
    "stem_right": 6.9,   # right turn from the minor street
    "stem_left": 6.8,    # left turn from the minor street, T-junction
    "right_stem": 4.1,   # left turn from the major street
}

EGO_V, EGO_D_STOP = 0, 6           # obs[0] = ego speed, obs[6] = d_stop (m)
TAU_OFFSET, PI_ROW_OFFSET = 9, 15  # time to the conflict zone (s), right-of-way flag
PED_OFFSET = 19                    # type one-hot: 18 vehicle, 19 pedestrian, 20 motorcycle
STOP_DECEL = 5.0                   # m/s^2, the env's STOP action (env/sumo_env.py _apply_action)
STOP_MARGIN = 1.0                  # m in front of the stop line
DT = 0.1                           # s, one decision step


class RuleBasedROWPolicy(RuleBasedTTCPolicy):
    """TTC gate plus gap acceptance for vehicles that have right of way.

    Before the ego has entered the junction (d_stop > 0), and once it is within
    braking distance of the stop line (d_stop <= v^2 / (2 * 5 m/s^2) + v * dt
    + 1 m, i.e. the last moment STOP can still halt it before the line), it
    STOPs if any tracked vehicle or motorcycle that has priority over it
    (pi_row = 0.8, B5) will reach the conflict zone in less than the critical
    headway t_c of the ego's manoeuvre. Otherwise it applies the TTC gate.
    Pedestrians are left to the TTC gate (the HCM gives no gap for them).
    Manoeuvres in which no vehicle has priority over the ego (left_stem,
    left_right, right_left) never trigger the gap check, so there the policy
    is identical to the TTC gate. No tuning, no learning.
    """

    def __init__(self, obs_dim=135, ego_maneuver="stem_right", ttc_threshold=3.0, device="cpu"):
        super().__init__(obs_dim=obs_dim, ttc_threshold=ttc_threshold, device=device)
        self.ego_maneuver = ego_maneuver
        self.t_c = CRITICAL_HEADWAY_S.get(ego_maneuver)  # None: nobody has priority over the ego

    def must_wait(self, obs) -> bool:
        """True if a priority vehicle is closer to the conflict zone than t_c."""
        if self.t_c is None:
            return False
        o = np.asarray(obs, dtype=np.float32).flatten()
        v, d_stop = float(o[EGO_V]), float(o[EGO_D_STOP])
        if d_stop <= 0.0:  # already in the junction: committed
            return False
        if d_stop > v * v / (2.0 * STOP_DECEL) + v * DT + STOP_MARGIN:
            return False   # still far: decide later
        for i in range(N_AGENTS):
            base = AGENT_BASE + i * AGENT_DIM
            if base + MASK_OFFSET >= len(o) or float(o[base + MASK_OFFSET]) < 0.5:
                continue
            if float(o[base + PED_OFFSET]) >= 0.5:
                continue
            if float(o[base + PI_ROW_OFFSET]) > 0.7 and float(o[base + TAU_OFFSET]) < self.t_c:
                return True
        return False

    def get_action(self, obs, deterministic=True):
        obs_arr = np.asarray(obs, dtype=np.float32).flatten()
        if len(obs_arr) < AGENT_BASE:
            return STOP, 0.0, 0.0, None
        if self.must_wait(obs_arr):
            return STOP, 0.0, 0.0, None
        return super().get_action(obs_arr, deterministic)

    def save(self, path):
        import json
        meta_path = path if path.endswith(".json") else path + ".rule_meta.json"
        with open(meta_path, "w") as f:
            json.dump({"policy_type": "rule_based_row",
                       "rule": "STOP near the line if a priority vehicle is < t_c from the conflict zone; else TTC gate",
                       "ego_maneuver": self.ego_maneuver, "t_c": self.t_c,
                       "t_c_source": "HCM 2010 ch. 19 base critical headways, four-lane major street, t_3LT = 0.7 s",
                       "ttc_threshold": self.ttc_threshold}, f)
