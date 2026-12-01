"""Replay the rule-based reference on given seeds and print outcome and length, for comparison
with the cluster eval_metrics.csv rows. Usage: repro_rb.py REPO SCEN MAN SEED0 N"""
import sys, os, warnings
warnings.filterwarnings("ignore")
REPO, SCEN, MAN, S0, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, REPO); os.chdir(REPO)
from env.sumo_env import SumoEnv
from models.rule_based_policy import RuleBasedTTCPolicy
env = SumoEnv(scenario_name=SCEN, ego_maneuver=MAN, use_intent=False, buildings=True, style_filter=None)
pol = RuleBasedTTCPolicy(obs_dim=int(env.observation_space.shape[0]))
for ep in range(N):
    obs, _ = env.reset(seed=S0 + ep); pol.reset_hidden(); info = {}
    for k in range(500):
        a, _, _, _ = pol.get_action(obs, deterministic=True)
        obs, r, te, tr, info = env.step(a)
        if te or tr: break
    st = "collision" if info.get("collision") else ("success" if info.get("success") else "timeout")
    print("RES", S0 + ep, st, k + 1, flush=True)
env.close()
