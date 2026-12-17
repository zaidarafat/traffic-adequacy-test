"""Paper 1, revision for the dissertation topic "suitability of synthetic time series for training machine
learning models" (pre-specified 17 Dec 2026, before any run): train on synthetic, test on real (TSTR).

    python 24_tstr.py --data data/cesnet_institutions.npz --workers 3
    python 24_tstr.py --all                       # combined summary of every dataset that has been run

Question: when a forecasting model is trained on a synthetic series instead of a real one, is it worse on real
traffic than the natural variation between real periods allows, and do the decisions of the calibrated test
predict this?

Design
  * task: one-hour-ahead forecast of log(1 + x) of the source's own reference period (the held-out real period of
    12_real_test.py); horizon h = slots_per_day / 24; features at origin t: the last L = slots_per_day / 12 values
    (two hours), the value one day before the target, and sine/cosine of the daily and weekly phase of the target;
  * models: ridge regression (alpha = 1, standardized features) and gradient-boosted trees
    (scikit-learn HistGradientBoostingRegressor, 200 iterations, other settings default, random_state 0);
  * error E = mean absolute error on the reference period;
  * candidates: the three series of every generator in results/<tag>/synthetic/ and the real control period;
    utility ratio U = E(trained on the candidate) / E(trained on the real training block adjacent to the
    reference, of the same length) for the same source;
  * natural variability: for the first 100 pool sources (the largest; data/<tag>_pool.npz), U = E(far training
    block) / E(near training block); a candidate is training-inadequate for a model if its U exceeds the 95 %
    quantile of the pool ratios of the other sources (leave-one-source-out), and training-inadequate if this holds
    for either model;
  * association: AUC of 1 - min p (proposed test, eight criteria) and of 1 - p of the marginal criteria and of
    every published metric (results/<tag>/real_test_v3/pvalues.csv) for training inadequacy; share of training-
    inadequate candidates among those the test rejects and accepts; per generator: median U and share inadequate;
    --all: Spearman correlation over generators x datasets between the test's rejection rate and the share of
    training-inadequate series.
Output: results/<tag>/tstr/rows.csv, items.csv, summary_tstr.txt; results/tstr_combined/summary_tstr_all.txt
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
os.environ.setdefault("OMP_NUM_THREADS", "1")
from trafficfid.config import WEEK, EVAL_WEEKS, ALL_GENERATORS, SLOTS_PER_DAY
from trafficfid.data import load, split

N_POOL = 100
DATASETS = ["cesnet_institutions", "cesnet_subnets", "geant", "abilene", "telecom_italia", "ilager_hosts"]
CRIT8 = ["KS", "W1", "ACF_err", "H_err", "alpha_err", "MMD_win", "VT_err", "PROF_err"]
PUB = ["discriminative", "predictive", "context_fid", "precision", "recall", "authenticity"]
_G = {}


def _init(data_path, root):
    X, names = load(data_path)
    pool_path = data_path.replace(".npz", "_pool.npz")
    XP, pnames = load(pool_path) if os.path.exists(pool_path) else (X, names)
    XP, pnames = XP[:N_POOL].copy(), list(pnames[:N_POOL])
    gens = {g: np.load(os.path.join(root, "synthetic", f"{g}.npz"))["Y"] for g in ALL_GENERATORS
            if g != "REAL-ctrl" and os.path.exists(os.path.join(root, "synthetic", f"{g}.npz"))}
    _G.update(X=X, names=names, XP=XP, pnames=pnames, gens=gens)


def features(x):
    spd = SLOTS_PER_DAY
    h, L = max(1, spd // 24), max(1, spd // 12)
    z = np.log1p(np.maximum(np.asarray(x, float), 0))
    t = np.arange(max(L - 1, spd - h), len(z) - h)
    cols = [z[t - l] for l in range(L)] + [z[t + h - spd]]
    ph_d = 2 * np.pi * ((t + h) % spd) / spd
    ph_w = 2 * np.pi * ((t + h) % WEEK) / WEEK
    cols += [np.sin(ph_d), np.cos(ph_d), np.sin(ph_w), np.cos(ph_w)]
    return np.column_stack(cols), z[t + h]


def models():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingRegressor
    return {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "gbt": HistGradientBoostingRegressor(max_iter=200, random_state=0)}


def errors(train, Xr, yr):
    Xt, yt = features(train)
    out = {}
    for nm, m in models().items():
        m.fit(Xt, yt)
        out[nm] = float(np.mean(np.abs(m.predict(Xr) - yr)))
    return out


def work(job):
    role, idx = job
    n = EVAL_WEEKS * WEEK
    x = (_G["XP"] if role == "pool" else _G["X"])[idx]
    name = str((_G["pnames"] if role == "pool" else _G["names"])[idx])
    p = split(x)
    ref = p["ref"]
    Xr, yr = features(ref)
    blocks = [p["train"][b * n:(b + 1) * n] for b in range(len(p["train"]) // n)]
    items = [("FAR", 0, blocks[0]), ("NEAR", 0, blocks[-1])]
    if role == "cand":
        items += [("REAL-ctrl", 0, p["ctrl"])]
        items += [(g, r, Y[idx, r].astype(float)) for g, Y in _G["gens"].items() for r in range(Y.shape[1])]
    out = []
    for g, r, y in items:
        y = np.clip(np.nan_to_num(y, nan=0, posinf=100 * ref.max()), 0, 100 * ref.max())
        for mdl, e in errors(y, Xr, yr).items():
            out.append({"role": role, "source": name, "generator": g, "rep": r, "model": mdl, "E": e})
    return out


def key(v):
    try:
        return repr(float(v))
    except (TypeError, ValueError):
        return str(v)


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    if label.all() or (~label).all():
        return np.nan
    r = pd.Series(score).rank().to_numpy()
    n1 = label.sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (~label).sum()))


def analyse(tag):
    root = os.path.join("results", tag)
    R = pd.read_csv(os.path.join(root, "tstr", "rows.csv"), dtype={"source": str})
    R["skey"] = R.source.map(key)
    E = R.pivot_table(index=["role", "skey", "generator", "rep"], columns="model", values="E").reset_index()
    mdl = [c for c in ["ridge", "gbt"] if c in E]
    near = E[E.generator == "NEAR"].set_index(["role", "skey"])[mdl]
    far = E[E.generator == "FAR"].set_index(["role", "skey"])[mdl]
    poolU = (far / near).loc["pool"]
    C = E[(E.role == "cand") & ~E.generator.isin(["NEAR", "FAR"])].copy()
    for m in mdl:
        C[f"U_{m}"] = C[m].to_numpy() / near.loc["cand"].loc[C.skey, m].to_numpy()
        C[f"thr_{m}"] = [poolU.loc[poolU.index != s, m].quantile(0.95) for s in C.skey]
        C[f"inad_{m}"] = C[f"U_{m}"] > C[f"thr_{m}"]
    C["inadequate"] = C[[f"inad_{m}" for m in mdl]].any(axis=1)
    P = pd.read_csv(os.path.join(root, "real_test_v3", "pvalues.csv"))
    P["skey"] = P.source.map(key)
    P["minp"] = P[[f"p_{c}" for c in CRIT8]].min(axis=1)
    P["p_marginal"] = P[["p_KS", "p_W1"]].min(axis=1)
    C = C.merge(P[["skey", "generator", "rep", "minp", "accept_test", "p_marginal"] + [f"p_{m}" for m in PUB if f"p_{m}" in P]],
                on=["skey", "generator", "rep"], how="left")
    C.to_csv(os.path.join(root, "tstr", "items.csv"), index=False)
    G = C.groupby("generator").agg(**{f"median_U_{m}": (f"U_{m}", "median") for m in mdl},
                                   **{f"inadequate_{m}": (f"inad_{m}", "mean") for m in mdl},
                                   inadequate=("inadequate", "mean"), test_reject=("accept_test", lambda v: 1 - v.mean()))
    G = G.loc[[g for g in ALL_GENERATORS if g in G.index]]
    tests = {"proposed": 1 - C.minp, "marginal": 1 - C.p_marginal, **{m: 1 - C[f"p_{m}"] for m in PUB if f"p_{m}" in C}}
    A = pd.DataFrame({t: {"AUC": auc(s, C.inadequate)} for t, s in tests.items()}).T
    rej = ~C.accept_test.astype(bool)
    lines = [f"{tag}: {C.skey.nunique()} test sources, {len(poolU)} pool sources for the natural ratio; "
             f"pool ratio far/near, median {poolU.median().round(3).to_dict()}, 95 % quantile {poolU.quantile(0.95).round(3).to_dict()}",
             "", "Per generator (U = error when trained on the candidate / error when trained on the near real block)",
             G.round(3).to_string(), "", "AUC of each test for training inadequacy (either model)", A.round(3).to_string(), "",
             f"P(inadequate | rejected by the test) = {C.inadequate[rej].mean():.3f}, P(inadequate | accepted) = {C.inadequate[~rej].mean():.3f}"]
    txt = "\n".join(lines)
    open(os.path.join(root, "tstr", "summary_tstr.txt"), "w", encoding="utf-8").write(txt)
    print(txt)
    return G.assign(dataset=tag), A.assign(dataset=tag)


def combined():
    Gs, As = [], []
    for t in DATASETS:
        if os.path.exists(os.path.join("results", t, "tstr", "rows.csv")):
            g, a = analyse(t)
            Gs.append(g.reset_index()); As.append(a.reset_index().rename(columns={"index": "test"}))
    G, A = pd.concat(Gs), pd.concat(As)
    out = os.path.join("results", "tstr_combined")
    os.makedirs(out, exist_ok=True)
    G.to_csv(os.path.join(out, "by_generator_all.csv"), index=False)
    A.to_csv(os.path.join(out, "auc_all.csv"), index=False)
    ok = G.generator != "REAL-ctrl"
    rho = G.loc[ok, "test_reject"].corr(G.loc[ok, "inadequate"], method="spearman")
    with open(os.path.join(out, "summary_tstr_all.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write("Share of training-inadequate series by generator and dataset\n" +
                G.pivot(index="generator", columns="dataset", values="inadequate").round(2).to_string() + "\n\n")
        f.write("Rejection rate of the proposed test\n" +
                G.pivot(index="generator", columns="dataset", values="test_reject").round(2).to_string() + "\n\n")
        f.write("AUC for training inadequacy\n" + A.pivot(index="test", columns="dataset", values="AUC").round(2).to_string() + "\n\n")
        f.write(f"Spearman correlation over generators x datasets (without REAL-ctrl), test rejection rate vs share "
                f"training-inadequate: {rho:.2f} (n = {ok.sum()})\n")
    print(open(os.path.join(out, "summary_tstr_all.txt"), encoding="utf-8").read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.all:
        return combined()
    tag = os.path.splitext(os.path.basename(a.data))[0]
    root = os.path.join("results", tag)
    out = os.path.join(root, "tstr")
    os.makedirs(out, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    f_rows = os.path.join(out, "rows.csv")
    done = pd.read_csv(f_rows, dtype={"source": str}) if os.path.exists(f_rows) else pd.DataFrame(columns=["role", "source"])
    have = set(zip(done.role, done.source.astype(str)))
    _init(a.data, root)
    jobs = [("pool", j) for j in range(len(_G["XP"])) if ("pool", str(_G["pnames"][j])) not in have] + \
           [("cand", s) for s in range(len(_G["X"])) if ("cand", str(_G["names"][s])) not in have]
    log = open(os.path.join("logs", f"24_tstr_{tag}.log"), "a", encoding="utf-8")
    msg = (f"=== {time.ctime()}  {a.data}  pool {len(_G['XP'])}  test {len(_G['X'])}  generators {list(_G['gens'])}  "
           f"jobs {len(jobs)}  workers {a.workers}")
    print(msg); log.write(msg + "\n"); log.flush()
    rows = done.to_dict("records")
    t0 = time.time()
    save = lambda: pd.DataFrame(rows).to_csv(f_rows, index=False)
    if a.workers > 1 and jobs:
        import multiprocessing as mproc
        with mproc.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.data, root)) as pool:
            for k, res in enumerate(pool.imap_unordered(work, jobs)):
                rows += res
                if k % 10 == 9 or k == len(jobs) - 1:
                    save()
                    m = f"  {k + 1}/{len(jobs)} sources, {(time.time() - t0) / 60:.1f} min"
                    print(m, flush=True); log.write(m + "\n"); log.flush()
    else:
        for k, j in enumerate(jobs):
            rows += work(j)
            if k % 10 == 9 or k == len(jobs) - 1:
                save()
                print(f"  {k + 1}/{len(jobs)} sources, {(time.time() - t0) / 60:.1f} min", flush=True)
    save()
    log.write(f"=== finished {time.ctime()}, {(time.time() - t0) / 60:.1f} min\n"); log.close()
    analyse(tag)


if __name__ == "__main__":
    main()
