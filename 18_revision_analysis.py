"""Major revision of Paper 1 (supervisor's review, 9 Dec 2026): analysis of the real-data baselines,
the estimator sensitivity, the exchangeability diagnostics and the downstream (QoS) experiment over
many sources. Reads results/<tag>/real_test_v3/raw_rows.csv (12_real_test.py) and
results/<tag>/real_baselines/rows.csv (17_real_baselines.py); writes results/<tag>/revision/.

Pre-specified 9 Dec 2026, before any run:
  * every test (proposed test, its estimator variants and every baseline) uses the same pooled
    leave-one-source-out null and the same calibrated rule: the threshold on the (minimum) p-value
    is the largest value at which at most 5 % of the pool members are rejected; a single statistic
    is a test with K = 1, the multi-scale MMD a test with K = 3;
  * the published metrics were computed only for the first 100 pool sources (they need a trained
    network); the proposed test is therefore also reported with the null restricted to the same
    sources ("same pool");
  * known-truth balanced accuracy BA = (acceptance of REAL-ctrl + rejection of IID and SEAS-IID) / 2;
  * exchangeability diagnostics: share of pool members with p <= 0.05 per criterion (leave-one-source-
    out), and a Kolmogorov-Smirnov comparison of the discrepancies of the far (weeks 1-10) and near
    (weeks 11-20) training blocks of the pool;
  * downstream experiment: QoS error D = mean |log ratio| of the nine queueing statistics of
    trafficfid/baselines.py between an item and the reference of its source; its natural variability
    is the leave-one-source-out distribution of D over the pool, and a candidate is downstream-
    inadequate if its D exceeds the 95 % quantile (p_D <= 0.05). Reported per generator: median D,
    share downstream-inadequate, rejection rate of each test; per candidate: AUC of 1 - p (min-p) of
    every test for downstream inadequacy and the rate of downstream inadequacy among rejected and
    accepted candidates; Spearman correlation of the generator-level rates over all datasets.

    python 18_revision_analysis.py --data data/cesnet_institutions.npz
    python 18_revision_analysis.py --all            # all five datasets and the combined tables
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CRIT8 = ["KS", "W1", "ACF_err", "H_err", "alpha_err", "MMD_win", "VT_err", "PROF_err"]
PUB = ["discriminative", "predictive", "context_fid", "precision", "recall", "authenticity"]
HIB = {"discriminative": False, "predictive": False, "context_fid": False, "precision": True, "recall": True, "authenticity": True}
DATASETS = ["cesnet_institutions", "cesnet_subnets", "geant", "abilene", "telecom_italia"]
QOS = [f"{k}@{r}" for r in (0.5, 0.7, 0.9) for k in ("qmean", "q99", "ovf")]


def key(v):
    try:
        return repr(float(v))
    except (TypeError, ValueError):
        return str(v)


def loso_p(vals, srcs, pool_vals, pool_srcs, larger_is_worse=True):
    """Leave-one-source-out p-values of `vals` against the pool."""
    pv = np.asarray(pool_vals, float)
    ok = np.isfinite(pv)
    pv, ps = pv[ok], np.asarray(pool_srcs)[ok]
    if not larger_is_worse:
        pv, vals = -pv, -np.asarray(vals, float)
    srt = np.sort(pv)
    by = pd.Series(pv).groupby(ps).apply(lambda v: np.sort(v.values)).to_dict()
    out = np.empty(len(vals))
    for i, (v, s) in enumerate(zip(vals, srcs)):
        if not np.isfinite(v):
            out[i] = np.nan; continue
        ge = len(srt) - np.searchsorted(srt, v, "left")
        own = by.get(s)
        n_own = 0 if own is None else len(own)
        ge_own = 0 if own is None else n_own - np.searchsorted(own, v, "left")
        out[i] = (1 + ge - ge_own) / (len(srt) - n_own + 1)
    return out


def calibrate(minp_pool, level=0.05):
    mp = np.asarray(minp_pool, float)
    mp = mp[np.isfinite(mp)]
    cand = [t for t in np.unique(mp) if np.mean(mp <= t) <= level]
    return float(max(cand)) if cand else 0.0


def load_dataset(tag):
    root = os.path.join("results", tag)
    A = pd.read_csv(os.path.join(root, "real_test_v3", "raw_rows.csv"))
    B = pd.read_csv(os.path.join(root, "real_baselines", "rows.csv"))
    for D in (A, B):
        D["skey"] = D["source"].map(key)
    A = A.drop_duplicates(["role", "skey", "generator", "rep"])
    REF = B[B.role == "ref"].drop_duplicates("skey").set_index("skey")
    B = B[B.role != "ref"].drop_duplicates(["role", "skey", "generator", "rep"])
    M = A.merge(B.drop(columns=["source"]), on=["role", "skey", "generator", "rep"], how="inner")
    return M, REF


def analyse(tag, out_root=None):
    M, REF = load_dataset(tag)
    out = out_root or os.path.join("results", tag, "revision")
    os.makedirs(out, exist_ok=True)
    pool, cand = M[M.role == "pool"].copy(), M[M.role == "cand"].copy()
    # ---------------- QoS error of every item against the reference of its source
    def qerr(D):
        R = REF.loc[D.skey, QOS].values
        C = D[QOS].values
        return np.mean(np.abs(np.log((C + 1e-3) / (R + 1e-3))), axis=1)
    pool["D"], cand["D"] = qerr(pool), qerr(cand)
    # ---------------- per-statistic LOSO p-values (pool members against the pool without their source)
    stats_ = CRIT8 + ["H_whittle_err", "H_wavelet_err", "H_dfa_err", "alpha_k1_err", "alpha_k5_err",
                      "C2ST_LR", "C2ST_GB", "D"] + [c for c in M.columns if c.startswith("MSMMD_")] + [m for m in PUB if m in M]
    msc = [c for c in M.columns if c.startswith("MSMMD_")]
    P, C = {}, {}
    for m in stats_:
        liw = not HIB.get(m, False)
        P[m] = loso_p(pool[m].values, pool.skey.values, pool[m].values, pool.skey.values, liw)
        C[m] = loso_p(cand[m].values, cand.skey.values, pool[m].values, pool.skey.values, liw)
    pub_pool = pool[PUB[0]].notna().values if PUB[0] in pool else np.zeros(len(pool), bool)
    pub_src = set(pool.skey[pub_pool])
    P_same, C_same = {}, {}
    for m in CRIT8:                     # proposed test with the null of the published metrics (same sources)
        P_same[m] = loso_p(pool[m].values[pub_pool], pool.skey.values[pub_pool], pool[m].values[pub_pool], pool.skey.values[pub_pool])
        C_same[m] = loso_p(cand[m].values, cand.skey.values, pool[m].values[pub_pool], pool.skey.values[pub_pool])

    def test(names, Pd=P, Cd=C, mask=None):
        mp_pool = np.nanmin(np.column_stack([Pd[n] for n in names]), axis=1)
        if mask is not None:
            mp_pool = mp_pool[mask] if len(mp_pool) == len(mask) else mp_pool
        thr = calibrate(mp_pool)
        mp_c = np.nanmin(np.column_stack([Cd[n] for n in names]), axis=1)
        return mp_c > thr, thr, float(np.mean(mp_pool <= thr)), mp_c
    variants = {"proposed": CRIT8}
    for v in ["H_whittle_err", "H_wavelet_err", "H_dfa_err"]:
        variants[f"proposed[{v[:-4]}]"] = [v if c == "H_err" else c for c in CRIT8]
    for v in ["alpha_k1_err", "alpha_k5_err"]:
        variants[f"proposed[{v[:-4]}]"] = [v if c == "alpha_err" else c for c in CRIT8]
    tests = dict(variants)
    tests.update({"marginal": ["KS", "W1"], "H only (consensus)": ["H_err"], "H only (Whittle)": ["H_whittle_err"],
                  "H only (wavelet)": ["H_wavelet_err"], "H only (DFA)": ["H_dfa_err"], "ACF only": ["ACF_err"], "MMD (32 intervals)": ["MMD_win"],
                  "multi-scale MMD": msc, "C2ST (LR)": ["C2ST_LR"], "C2ST (GB)": ["C2ST_GB"]})
    acc, info, minp = {}, {}, {}
    for t, names in tests.items():
        a, thr, self_rej, mp = test(names)
        acc[t], info[t], minp[t] = a, {"threshold": thr, "pool_self_rejection": self_rej, "pool_size": int(np.isfinite(np.column_stack([P[n] for n in names])).all(1).sum())}, mp
    for m in [m for m in PUB if m in M]:
        a, thr, self_rej, mp = test([m], mask=pub_pool)
        acc[m], info[m], minp[m] = a, {"threshold": thr, "pool_self_rejection": self_rej, "pool_size": int(pub_pool.sum())}, mp
    a, thr, self_rej, mp = test(CRIT8, Pd=P_same, Cd=C_same)
    acc["proposed (same pool as published)"], minp["proposed (same pool as published)"] = a, mp
    info["proposed (same pool as published)"] = {"threshold": thr, "pool_self_rejection": self_rej, "pool_size": int(pub_pool.sum())}
    A = pd.DataFrame(acc)
    A["generator"] = cand.generator.values
    # DGAN-long: sources whose attribute the generator never produced received sequences of other sources;
    # report the acceptance on the sources it did generate separately ("DGAN-long, own")
    fl = os.path.join("results", tag, "synthetic", "DGAN-long.npz")
    if os.path.exists(fl) and (A.generator == "DGAN-long").any():
        miss = np.load(fl)["missing"]
        names = [key(v) for v in np.load(os.path.join("data", f"{tag}.npz"), allow_pickle=True)["names"]]
        own = {names[i] for i in range(len(names)) if miss[i] == 0}
        sel = (A.generator == "DGAN-long").values & cand.skey.isin(own).values
        extra = A[sel].copy()
        extra["generator"] = "DGAN-long, own"
        A = pd.concat([A, extra])
        info_own = int(len(own))
    else:
        info_own = None
    rates = A.groupby("generator").mean().T
    gens = [g for g in ["REAL-ctrl", "IID", "SEAS-IID", "SEAS-AR1", "SEAS-fGn", "RGAN", "TVAE", "DDPM", "DeepAR", "DGAN", "DGAN-long", "DGAN-long, own", "Diffusion-TS"] if g in rates.columns]
    rates = rates[gens]
    ba = {}
    for t in rates.index:
        mem = A[A.generator.isin(["IID", "SEAS-IID"])][t]
        ba[t] = 0.5 * (rates.loc[t, "REAL-ctrl"] + (1 - mem.mean()))
    rates["BA"] = pd.Series(ba)
    I = pd.DataFrame(info).T
    rates = rates.join(I)
    rates.to_csv(os.path.join(out, "acceptance_all_tests.csv"))
    # ---------------- exchangeability diagnostics
    ex = {}
    for m in CRIT8:
        far = pool[pool.rep == 0][m].values
        near = pool[pool.rep == 1][m].values
        ks = stats.ks_2samp(far, near)
        ex[m] = {"pool_share_p<=0.05": float(np.mean(P[m] <= 0.05)), "pool_share_p<=0.10": float(np.mean(P[m] <= 0.10)),
                 "far_median": float(np.median(far)), "near_median": float(np.median(near)), "KS_far_near_p": float(ks.pvalue),
                 "REALctrl_share_p<=0.05": float(np.mean(C[m][cand.generator.values == "REAL-ctrl"] <= 0.05))}
    EX = pd.DataFrame(ex).T
    EX.to_csv(os.path.join(out, "exchangeability.csv"))
    # ---------------- estimator agreement on the real references
    est = REF[[c for c in REF.columns if c.startswith("est_")]].dropna(how="all")
    E = {"median": est.median(), "IQR": est.quantile(0.75) - est.quantile(0.25)}
    E = pd.DataFrame(E)
    hcols = ["est_H_dfa", "est_H_wavelet", "est_H_whittle", "est_H_consensus"]
    corr = est[hcols].corr(method="spearman")
    acols = ["est_alpha_k1", "est_alpha_k2", "est_alpha_k5"]
    acorr = est[acols].replace([np.inf, -np.inf], np.nan).corr(method="spearman")
    # ---------------- downstream experiment
    pD = C["D"]
    cand["p_D"] = pD
    cand["down_inadequate"] = pD <= 0.05
    pool_D_q95 = float(np.quantile(pool.D, 0.95))
    rows = []
    for g in [g for g in gens if g != "DGAN-long, own"]:
        s = cand.generator.values == g
        r = {"generator": g, "median_D": float(np.median(cand.D.values[s])), "share_downstream_inadequate": float(cand.down_inadequate.values[s].mean())}
        for t in ["proposed", "marginal", "H only (Whittle)", "multi-scale MMD", "C2ST (GB)", "predictive", "discriminative", "recall"]:
            if t in acc:
                r[f"reject[{t}]"] = float(1 - acc[t][s].mean())
        rows.append(r)
    G = pd.DataFrame(rows)
    # many-source comparison with the real control: mean D of a generator minus mean D of REAL-ctrl,
    # 95 % cluster-bootstrap interval over test sources (2000 resamples)
    rng = np.random.default_rng(7)
    srcs = np.array(sorted(cand.skey.unique()))
    Dg = cand.groupby(["generator", "skey"]).D.mean().unstack()
    ctrl = Dg.loc["REAL-ctrl", srcs].values
    boots = rng.integers(0, len(srcs), (2000, len(srcs)))
    lo, hi, md = [], [], []
    for g in G.generator:
        v = Dg.loc[g, srcs].values - ctrl
        b = np.nanmean(v[boots], axis=1)
        md.append(float(np.nanmean(v))); lo.append(float(np.quantile(b, 0.025))); hi.append(float(np.quantile(b, 0.975)))
    G["mean_D"] = [float(cand.D[cand.generator == g].mean()) for g in G.generator]
    G["dD_vs_ctrl"], G["dD_lo"], G["dD_hi"] = md, lo, hi
    G.to_csv(os.path.join(out, "downstream_by_generator.csv"), index=False)
    y = cand.down_inadequate.values
    au = {}
    for t, mp in minp.items():
        ok = np.isfinite(mp)
        if y[ok].sum() and (~y[ok]).sum():
            au[t] = {"AUC(1-minp -> downstream inadequate)": float(stats.mannwhitneyu(-mp[ok][y[ok]], -mp[ok][~y[ok]]).statistic / (y[ok].sum() * (~y[ok]).sum())),
                     "Spearman(1-minp, D)": float(stats.spearmanr(-mp[ok], cand.D.values[ok]).statistic),
                     "median D | rejected": float(np.median(cand.D.values[ok][~acc[t][ok]])) if (~acc[t][ok]).any() else np.nan,
                     "median D | accepted": float(np.median(cand.D.values[ok][acc[t][ok]])) if acc[t][ok].any() else np.nan,
                     "P(inadequate | rejected)": float(y[ok][~acc[t][ok]].mean()) if (~acc[t][ok]).any() else np.nan,
                     "P(inadequate | accepted)": float(y[ok][acc[t][ok]].mean()) if acc[t][ok].any() else np.nan}
    AU = pd.DataFrame(au).T
    AU.to_csv(os.path.join(out, "downstream_auc.csv"))
    cand[["skey", "generator", "rep", "D", "p_D"]].to_csv(os.path.join(out, "downstream_items.csv"), index=False)
    # single-trace (one source) downstream decision vs many-source: share of REAL-ctrl judged inadequate
    with open(os.path.join(out, "summary_revision.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
        f.write(f"{tag}: pool {pool.skey.nunique()} sources / {len(pool)} members; candidates {len(cand)}; DGAN-long generated {info_own} of the test sources\n\n")
        f.write("Acceptance rates, BA and calibration of every test (same pooled LOSO null, calibrated rule)\n")
        f.write(rates.round(3).to_string() + "\n\n")
        f.write("Exchangeability diagnostics (pool members against the pool without their source)\n" + EX.round(3).to_string() + "\n\n")
        f.write("Estimates on the real reference periods\n" + E.round(3).to_string() + "\n\nSpearman correlation of H estimators\n" +
                corr.round(2).to_string() + "\n\nSpearman correlation of Hill estimates (top 1, 2, 5 %)\n" + acorr.round(2).to_string() + "\n\n")
        f.write(f"Downstream (QoS) experiment: 95 % quantile of D over the pool = {pool_D_q95:.3f}\n" + G.round(3).to_string(index=False) + "\n\n")
        f.write("Per-candidate association of each test with downstream inadequacy\n" + AU.round(3).to_string() + "\n")
    print(open(os.path.join(out, "summary_revision.txt"), encoding="utf-8").read())
    return rates, G, AU, EX


def bench_equal(tag, n0=39, nser=10, reps=3, level=0.05):
    """Proposed test under the conditions of the published metrics on the benchmark: the first n0 null samples,
    the first nser twins and reps replicates, global decision by the calibrated minimum p-value (leave-one-out over the
    null samples, as on real data), because Holm with K = 8 cannot reject with 39 null samples (p >= 1/40)."""
    root = os.path.join("results", tag, "benchmark_baselines")
    out = []
    for s in range(nser):
        fn, fr = os.path.join(root, f"null_series{s:02d}.csv"), os.path.join(root, f"rows_series{s:02d}.csv")
        if not (os.path.exists(fn) and os.path.exists(fr)):
            continue
        N = pd.read_csv(fn).iloc[:n0]
        R = pd.read_csv(fr)
        R = R[R.rep < reps]
        V = N[CRIT8].values
        loo = []
        for k in range(n0):
            oth = np.delete(V, k, axis=0)
            loo.append(min((1 + (oth[:, i] >= V[k, i]).sum()) / n0 for i in range(len(CRIT8))))
        thr = calibrate(loo, level)
        for _, r in R.iterrows():
            mp = min((1 + (V[:, i] >= r[f"e_{c}"]).sum()) / (n0 + 1) for i, c in enumerate(CRIT8))
            out.append({"series": s, "defect": r.defect, "severity": r.severity, "rep": r.rep, "reject": mp <= thr})
    if not out:
        return None
    D = pd.DataFrame(out)
    P = D.groupby(["defect", "severity"]).reject.mean()
    return {"type_I": float(P.xs(0.0, level="severity").mean()),
            "mean_power": float(P.drop(index=0.0, level="severity").groupby(level="defect").mean().mean()),
            "by_defect": P.drop(index=0.0, level="severity").groupby(level="defect").mean()}


def combined(results):
    out = os.path.join("results", "revision_combined")
    os.makedirs(out, exist_ok=True)
    ba = pd.DataFrame({t: r["BA"] for t, (r, *_rest) in results.items()})
    ba.to_csv(os.path.join(out, "BA_all_tests.csv"))
    G = pd.concat([g.assign(dataset=t) for t, (_, g, *_r) in results.items()])
    G.to_csv(os.path.join(out, "downstream_by_generator_all.csv"), index=False)
    lines = []
    for t in [c for c in G.columns if c.startswith("reject[")]:
        ok = G[t].notna()
        rho = stats.spearmanr(G.loc[ok, t], G.loc[ok, "share_downstream_inadequate"])
        lines.append(f"{t}: Spearman with share downstream-inadequate over generators x datasets = {rho.statistic:.2f} (p = {rho.pvalue:.3g}, n = {ok.sum()})")
    for t in [c for c in G.columns if c.startswith("reject[")]:
        ok = G[t].notna() & (G.generator != "REAL-ctrl")
        rho = stats.spearmanr(G.loc[ok, t], G.loc[ok, "dD_vs_ctrl"])
        lines.append(f"{t}: Spearman with mean QoS error relative to the real control over generators x datasets = {rho.statistic:.2f} (p = {rho.pvalue:.3g}, n = {ok.sum()})")
    bench = {}
    for t in DATASETS:
        f = os.path.join("results", t, "benchmark_baselines", "power_by_defect_severity.csv")
        if os.path.exists(f):
            P = pd.read_csv(f, index_col=[0, 1])
            bench[(t, "type_I")] = P.xs(0.0, level=1).mean()
            bench[(t, "mean_power")] = P.drop(index=0.0, level=1).groupby(level=0).mean().mean()
            P.drop(index=0.0, level=1).groupby(level=0).mean().T.round(3).to_csv(os.path.join(out, f"benchmark_power_by_defect_{t}.csv"))
    eq = {}
    for t in DATASETS:
        r = bench_equal(t)
        if r is not None:
            eq[t] = r
            bench[(t, "type_I")]["proposed_equal39_calibrated"] = r["type_I"]
            bench[(t, "mean_power")]["proposed_equal39_calibrated"] = r["mean_power"]
            r["by_defect"].to_csv(os.path.join(out, f"benchmark_equal39_by_defect_{t}.csv"))
    if bench:
        pd.DataFrame(bench).round(3).to_csv(os.path.join(out, "benchmark_all_tests.csv"))
        lines.append("\nBenchmark (type I and mean power over defects), all tests\n" + pd.DataFrame(bench).round(3).to_string())
    AU = pd.concat([a.assign(dataset=t) for t, (_, _g, a, _e) in results.items()])
    AU.to_csv(os.path.join(out, "downstream_auc_all.csv"))
    with open(os.path.join(out, "summary_combined.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write("Known-truth BA of every test on all datasets\n" + ba.round(2).to_string() + "\n\n")
        f.write("\n".join(lines) + "\n\n")
        f.write("AUC of each test for downstream inadequacy\n" + AU.pivot_table(index=AU.index, columns="dataset", values="AUC(1-minp -> downstream inadequate)").round(2).to_string() + "\n")
    print(open(os.path.join(out, "summary_combined.txt"), encoding="utf-8").read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        res = {}
        for t in DATASETS:
            if os.path.exists(os.path.join("results", t, "real_baselines", "rows.csv")):
                res[t] = analyse(t)
        combined(res)
    else:
        analyse(os.path.splitext(os.path.basename(a.data))[0])


if __name__ == "__main__":
    main()
