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
