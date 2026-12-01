"""Point 3 analysis on collect2 output (two heading conventions).

impl = state exactly as the frozen code builds it (heading convention error)
corr = same raw observation, heading converted correctly (psi_math = pi/2 - psi_nav)

All TTC values capped at 10 s. Pre-specified cross-cell metric (fixed before any
correlation was computed): median 1 s relative-position error of tracked agents
with TTC_t < 5 s under the implemented surrogate; secondary: 1 s TTC_min
false-safe rate under the implemented surrogate.
"""
import sys, glob
import numpy as np, pandas as pd
from scipy import stats

D, FROZEN, OUTCSV = sys.argv[1], sys.argv[2], sys.argv[3]
CAP, THR = 10.0, 3.0
rng = np.random.default_rng(0)
pd.set_option("display.width", 250)


def load(prefix):
    out = []
    for f in sorted(glob.glob(f"{D}/{prefix}_*.csv.gz")):
        try:
            out.append(pd.read_csv(f))
        except Exception as e:
            print("skip", f, type(e).__name__)
    return pd.concat(out, ignore_index=True)


A, T = load("agents"), load("trans")
for df in (A, T):
    df["epkey"] = df.cell + "#" + df.driver + "#" + df.get("ckpt", pd.Series([""] * len(df))).fillna("").astype(str) + "#" + df.ep.astype(str)
c = lambda x: np.minimum(np.asarray(x, float), CAP)
RB, ARB = T[T.driver == "rb"].copy(), A[A.driver == "rb"].copy()
print(f"rows: trans={len(T)} agents={len(A)}; rule-based episodes={RB.epkey.nunique()} over {RB.cell.nunique()} cells; "
      f"DRPPO episodes={T[T.driver == 'drppo'].epkey.nunique()}")


def kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = np.mean(x == y); pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (po - pe) / (1 - pe)


def cluster_ci(vals, groups, f=np.mean, B=2000):
    vals, groups = np.asarray(vals), np.asarray(groups)
    ug = np.unique(groups); pos = {u: np.where(groups == u)[0] for u in ug}
    bs = [f(vals[np.concatenate([pos[u] for u in rng.choice(ug, len(ug))])]) for _ in range(B)]
    return np.percentile(bs, [2.5, 97.5])


# ============================================================ 1. heading bug: environment TTC
print("\n=== 1. environment TTC_min: implemented vs. correctly oriented (rule-based driver, all steps) ===")
ti, tc = c(RB.ttc_now_i), c(RB.ttc_now_c)
print(f"n steps={len(RB)}  Spearman rho={stats.spearmanr(ti, tc).correlation:.3f}  MAE={np.mean(np.abs(ti - tc)):.3f} s  "
      f"median |diff|={np.median(np.abs(ti - tc)):.3f} s")
ri, rc = ti < THR, tc < THR
print(f"risk (TTC<3 s) prevalence: implemented={ri.mean():.3f} correct={rc.mean():.3f}; agreement={np.mean(ri == rc):.3f}; "
      f"kappa={kappa(ri, rc):.3f}")
print(f"P(impl<3 | corr<3) = {ri[rc].mean():.3f}   P(impl<3 | corr>=3) = {ri[~rc].mean():.3f}")
# reward risk flag as the environment computes it (TTC at t+1 and ego speed at t+1)
nt = RB[(~RB.coll_next) & (~RB.succ_next)]
fi = (nt.ttc1_all_i < THR) & (nt.ego_v_next > 0.5); fc = (c(nt.ttc1_all_c) < THR) & (nt.ego_v_next > 0.5)
print(f"reward risk penalty (non-terminal steps n={len(nt)}): fires implemented={fi.mean():.3f}, would fire correct={fc.mean():.3f}; "
      f"disagree on {np.mean(fi != fc):.3f} of steps; missed true-risk steps={np.mean(~fi[fc]):.3f}; "
      f"spurious={np.mean(fi[~fc]):.3f}")
pre = RB.coll_within_1s.values
print(f"pre-collision steps (collision within 1 s, n={pre.sum()}): TTC<3 implemented={np.mean(ti[pre] < THR):.3f}, "
      f"correct={np.mean(tc[pre] < THR):.3f}; TTC==0 implemented={np.mean(ti[pre] <= 0.01):.3f}, correct={np.mean(tc[pre] <= 0.01):.3f}")
print("per cell risk agreement (kappa):")
for cell, g in RB.groupby("cell"):
    a, b = c(g.ttc_now_i) < THR, c(g.ttc_now_c) < THR
    print(f"   {cell:20s} kappa={kappa(a, b):+.3f} agree={np.mean(a == b):.3f} prev_impl={a.mean():.3f} prev_corr={b.mean():.3f}")

# ============================================================ 2. rule-based gate
print("\n=== 2. rule-based reference gate (ignores agents with TTC <= 0.01 s) ===")
z = c(RB.ttc_now_i) <= 0.01
print(f"steps with some agent on a collision course (impl TTC_min <= 0.01): {z.mean():.3f}; action GO on those steps: "
      f"{np.mean(RB.a[z] == 3):.3f}; action GO when 0.01 < TTC_min < 3: {np.mean(RB.a[(~z) & (c(RB.ttc_now_i) < 3)] == 3):.3f}")
print(f"pre-collision steps: impl TTC_min <= 0.01 in {np.mean(z[pre]):.3f}; GO chosen in {np.mean(RB.a[pre] == 3):.3f}")
ep = RB.groupby("epkey").agg(cell=("cell", "first"), coll=("coll_next", "max"), succ=("succ_next", "max"))
print("rule-based outcomes per cell (40 episodes each):")
print(ep.groupby("cell")[["succ", "coll"]].mean().round(3).T.to_string())


# ============================================================ 3. agent propagation
def agent_err(df, hz, cv):
    p, y = ("_p1_", "_y1_") if hz == 1 else ("_pH_", "_yH_")
    d = df.dropna(subset=["dx" + y + cv, "dx" + p + cv])
    g = lambda f, s: d[f + s + cv].values
    pos = np.hypot(g("dx", p) - g("dx", y), g("dy", p) - g("dy", y))
    tx, ty = g("dx", y) - d["dx_0_" + cv].values, g("dy", y) - d["dy_0_" + cv].values
    px, py = g("dx", p) - d["dx_0_" + cv].values, g("dy", p) - d["dy_0_" + cv].values
    r2 = 1 - ((tx - px) ** 2 + (ty - py) ** 2).sum() / ((tx - tx.mean()) ** 2 + (ty - ty.mean()) ** 2).sum()
    vel = np.hypot(g("dvx", p) - g("dvx", y), g("dvy", p) - g("dvy", y))
    ttc = np.abs(c(g("ttc", p)) - c(g("ttc", y)))
    zero = np.hypot(tx, ty)
    return d, pos, r2, vel, ttc, zero


print("\n=== 3. per-agent propagation error, implemented vs. corrected heading (rule-based driver) ===")
summ = []
for hz in (1, 10):
    for typ in ("veh", "ped", "moto"):
        df = ARB[(ARB.type == typ) & (ARB.ttc0_i < 5)]
        if len(df) < 50:
            continue
        for cv in ("i", "c"):
            d, pos, r2, vel, ttc, zero = agent_err(df, hz, cv)
            summ.append(dict(h=f"{hz/10:.1f}s", type=typ, conv=cv, n=len(d), pos_med=np.median(pos), pos_p90=np.percentile(pos, 90),
                             zero_med=np.median(zero), incr_R2=r2, relvel_med=np.median(vel), agentTTC_MAE=ttc.mean()))
print("(tracked agents with implemented TTC_t < 5 s; zero_med = error of predicting no relative motion)")
print(pd.DataFrame(summ).round(3).to_string(index=False))

# ego-action coupling: true one-step change of relative longitudinal velocity vs ego speed change
print("\n-- ego-action coupling the surrogate omits (corrected convention, agents with |a_agent| small) --")
X = ARB.dropna(subset=["dvx_y1_c"]).merge(RB[["epkey", "t", "ego_v", "ego_v_next"]], on=["epkey", "t"], how="left")
X = X[(X.v_y1_c - X.v_0_c).abs() < 0.05]          # agent speed essentially unchanged
dego = X.ego_v_next - X.ego_v
ddvx = X.dvx_y1_c - X.dvx_0_c
sl = stats.linregress(dego, ddvx)
print(f"OLS d(dvx_rel) on d(v_ego): slope={sl.slope:+.3f} (constant-velocity physics: -1; surrogate: 0)  r={sl.rvalue:+.3f} n={len(X)}")

# ============================================================ 4. TTC_min prediction
print("\n=== 4. TTC_min prediction against SUMO, both conventions (rule-based driver) ===")
rows = []
for cv in ("i", "c"):
    for hz, P, S, Al in ((1, "ttc1_pred_", "ttc1_same_", "ttc1_all_"), (10, "ttcH_pred_", "ttcH_same_", "ttcH_all_")):
        d = RB.dropna(subset=[P + cv, Al + cv])
        p, s, a, now = c(d[P + cv]), c(d[S + cv].fillna(CAP)), c(d[Al + cv]), c(d["ttc_now_" + cv])
        r = a < THR; pr = d.coll_within_1s.values
        fs = (p[r] >= THR).astype(float)
        ci = cluster_ci(fs, d.epkey.values[r])
        rows.append(dict(conv=cv, h=f"{hz/10:.1f}s", n=len(d), MAE=np.mean(np.abs(p - a)), MAE_prop=np.mean(np.abs(p - s)),
                         MAE_cov=np.mean(np.abs(s - a)), MAE_persist=np.mean(np.abs(now - a)), risk_prev=r.mean(),
                         false_safe=fs.mean(), fs_lo=ci[0], fs_hi=ci[1], fs_persist=np.mean(now[r] >= THR),
                         false_alarm=np.mean(p[~r] < THR), precoll_fs=np.mean(p[pr] >= THR) if pr.sum() else np.nan,
                         n_precoll=int(pr.sum())))
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ============================================================ 5. pedestrian styles
print("\n=== 5. pedestrian 1 s error by behavioral style, corrected convention (constant-velocity error only) ===")
P = ARB[(ARB.type == "ped") & (ARB.ttc0_i < 5)]
d, pos, *_ = agent_err(P, 10, "c")
d = d.assign(pos=pos)
for st, g in d.groupby("ped_style"):
    print(f"   {st:16s} rows={len(g):6d} eps={g.epkey.nunique():3d} pos med={g.pos.median():.3f} p90={g.pos.quantile(.9):.3f}")
epm = d.groupby(["epkey", "ped_style"]).pos.median().reset_index()
grp = epm.ped_style.isin(["stop_midway", "hesitant"])
u = stats.mannwhitneyu(epm.pos[grp], epm.pos[~grp])
print(f"episode medians: stop_midway/hesitant {epm.pos[grp].median():.3f} m (n={grp.sum()}) vs others {epm.pos[~grp].median():.3f} m "
      f"(n={(~grp).sum()}); Mann-Whitney p={u.pvalue:.3g}")
d2, pos2, *_ = agent_err(P, 10, "i"); d2 = d2.assign(pos=pos2)
epm2 = d2.groupby(["epkey", "ped_style"]).pos.median().reset_index(); g2 = epm2.ped_style.isin(["stop_midway", "hesitant"])
print(f"implemented convention: stop/hesitant {epm2.pos[g2].median():.3f} vs others {epm2.pos[~g2].median():.3f}; "
      f"p={stats.mannwhitneyu(epm2.pos[g2], epm2.pos[~g2]).pvalue:.3g}")

# ============================================================ 6. cross-cell
print("\n=== 6. per-cell surrogate error vs. frozen success-rate deficits (n = 12 cells) ===")
cmpd = pd.read_csv(f"{FROZEN}/all_comparisons.csv"); base = pd.read_csv(f"{FROZEN}/baseline_per_cell_tier1.csv")
sr = cmpd[cmpd.metric == "success_rate"].pivot_table(index=["scenario", "maneuver"], columns="method", values="mean")
sr["drppo"] = base[base.metric == "success_rate"].set_index(["scenario", "maneuver"])["mean"]
sr["def_coupled"] = sr[["soft_hjb_aux", "eikonal_aux", "fusion_aux"]].mean(axis=1) - sr.drppo
sr["def_critic"] = sr[["hjb_aux", "cbf_aux"]].mean(axis=1) - sr.drppo
sr["def_gap"] = sr.def_coupled - sr.def_critic
rows = []
for cell, g in ARB.groupby("cell"):
    sc, mn = cell.split("/")
    gg = g[g.ttc0_i < 5]
    _, pi_, *_ = agent_err(gg, 10, "i"); _, pc_, *_ = agent_err(gg, 10, "c")
    _, _, _, _, _, zc = agent_err(gg, 10, "c")
    tt = RB[RB.cell == cell].dropna(subset=["ttcH_pred_i"])
    pi2, ai2 = c(tt.ttcH_pred_i), c(tt.ttcH_all_i); pc2, ac2 = c(tt.ttcH_pred_c), c(tt.ttcH_all_c)
    rows.append(dict(scenario=sc, maneuver=mn, types="+".join(sorted(g.type.unique())),
                     pos1s_impl=np.median(pi_), pos1s_corr=np.median(pc_), relerr_corr=np.median(pc_) / max(np.median(zc), 1e-6),
                     fs_impl=np.mean(pi2[ai2 < THR] >= THR), fs_corr=np.mean(pc2[ac2 < THR] >= THR),
                     kappa_env=kappa(c(RB[RB.cell == cell].ttc_now_i) < THR, c(RB[RB.cell == cell].ttc_now_c) < THR)))
pc = pd.DataFrame(rows).set_index(["scenario", "maneuver"]).join(sr[["drppo", "def_coupled", "def_critic", "def_gap"]])
print(pc.round(3).to_string())
pc.to_csv(OUTCSV)


def sp_perm(x, y, B=100000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    r0 = np.corrcoef(rx, ry)[0, 1]
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(B)])
    return r0, np.mean(np.abs(null) >= abs(r0) - 1e-12)


print("Spearman correlations, two-sided permutation p (100k permutations); deficit < 0 means loss vs DRPPO")
for m, tag in (("pos1s_impl", "PRIMARY"), ("fs_impl", "secondary"), ("pos1s_corr", "exploratory"),
               ("relerr_corr", "exploratory"), ("fs_corr", "exploratory"), ("kappa_env", "exploratory")):
    for t in ("def_coupled", "def_critic", "def_gap"):
        r0, p = sp_perm(pc[m], pc[t])
        print(f"   [{tag:11s}] rho({m:11s}, {t:11s}) = {r0:+.3f}  p = {p:.4f}")

# ============================================================ 7. driver robustness
print("\n=== 7. driver robustness: rule-based vs learned DRPPO driver on the shared cells ===")
for cell in sorted(T[T.driver == "drppo"].cell.unique()):
    for drv in ("rb", "drppo"):
        g = A[(A.cell == cell) & (A.driver == drv) & (A.ttc0_i < 5)]
        tt = T[(T.cell == cell) & (T.driver == drv)].dropna(subset=["ttcH_pred_i"])
        e = T[(T.cell == cell) & (T.driver == drv)].groupby("epkey").agg(s=("succ_next", "max"), k=("coll_next", "max"))
        out = f"{cell:20s} {drv:6s} eps={len(e):3d} SR={e.s.mean():.3f} CR={e.k.mean():.3f}"
        for cv in ("i", "c"):
            _, pos, *_ = agent_err(g, 10, cv)
            p, a = c(tt["ttcH_pred_" + cv]), c(tt["ttcH_all_" + cv])
            out += f" | {cv}: pos1s med={np.median(pos):.2f} TTC1s MAE={np.mean(np.abs(p - a)):.2f} FS={np.mean(p[a < THR] >= THR):.3f}"
        k = kappa(c(T[(T.cell == cell) & (T.driver == drv)].ttc_now_i) < THR, c(T[(T.cell == cell) & (T.driver == drv)].ttc_now_c) < THR)
        print(out + f" | env-risk kappa={k:.3f}")

# ============================================================ 8. occlusion audit
print("\n=== 8. occlusion audit: tracked agents behind an occluder still carry exact kinematics ===")
for typ, g in ARB.groupby("type"):
    o = g.nu < 0.5
    print(f"   {typ:4s} tracked rows={len(g):6d}  line-of-sight nu<0.5: {o.mean():.3f}; of these with finite position and speed: "
          f"{np.mean(np.isfinite(g[o].dx_0_i) & np.isfinite(g[o].v_0_i)):.3f}")
o = (ARB.nu < 0.5) & (ARB.ttc0_c < 3)
print(f"   occluded (nu<0.5) and in conflict (correct TTC<3): {o.sum()} rows in {ARB[o].epkey.nunique()} episodes")
