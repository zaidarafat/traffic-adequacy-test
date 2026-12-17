"""Paper 1, revision for the dissertation topic "suitability of synthetic time series under limited real data"
(pre-specified 17 Dec 2026, before any run): how many real sources does the calibrated test need?

    python 23_limited_real_data.py                 # all six datasets, results/limited_real_data/

No criterion is recomputed: the per-criterion discrepancies of every pool member and candidate are read from
results/<tag>/real_test_v3/raw_rows.csv (12_real_test.py), and the test is re-run with smaller pools.

Design
  * pool sizes J = 10, 20, 30, 50, 100, 200, 500 sources (only those below the dataset's pool) and the full pool;
  * for every J, 100 random subsets of the pool sources (seed [23, dataset, J, subset]); the pool of a subset
    holds both training blocks of each drawn source, as in 12_real_test.py;
  * every subset is a complete re-run of the frozen rule: per-criterion p-values against the subset without the
    candidate's own source (leave-one-source-out), minimum over the eight criteria, threshold = the largest value
    at which at most 5 % of the subset's own members are rejected;
  * reported per subset: threshold, the p-value resolution 1/(B + 1) with B = 2J - 2, pool self-check
    rejection, acceptance of the held-out real period (REAL-ctrl), rejection of IID and SEAS-IID, known-truth
    balanced accuracy BA = (REAL-ctrl acceptance + mean rejection of IID and SEAS-IID) / 2, and the acceptance
    of every generator;
  * check: the full pool reproduces results/<tag>/real_test_v3/pvalues.csv exactly (column accept_test);
  * second, reduced criterion set (added before the first full run, after the two-dataset check showed that with
    eight criteria small pools give no attainable threshold): the two criteria that carry the defects that
    matter for queueing, H_err and alpha_err (K = 2), with the same rule; the minimum-p calibration needs about
    B + 1 >= K / 0.05 pool members, i.e. about 80 sources for K = 8 but 20 sources for K = 2.
Output: results/limited_real_data/subsets.csv, by_size.csv, summary_limited_real_data.txt
"""
import os
import sys
import numpy as np
import pandas as pd

DATASETS = ["cesnet_institutions", "cesnet_subnets", "geant", "abilene", "telecom_italia", "ilager_hosts"]
CRIT8 = ["KS", "W1", "ACF_err", "H_err", "alpha_err", "MMD_win", "VT_err", "PROF_err"]
SIZES = [10, 20, 30, 50, 100, 200, 500]
N_SUB = 100
OUT = os.path.join("results", "limited_real_data")


def key(v):
    try:
        return repr(float(v))
    except (TypeError, ValueError):
        return str(v)


def pvalues(Pv, Ps, Qv, Qs):
    """p-values (1 + #{pool >= e}) / (B + 1) of query rows against the pool rows of other sources.
    Pv (m, K) pool values, Ps (m,) pool source ids, Qv (q, K) query values, Qs (q,) query source ids
    (a query source that is not in the pool has id -1)."""
    m, K = Pv.shape
    n_src = int(max(Ps.max(), Qs.max())) + 1
    order = np.argsort(Ps, kind="stable")
    cnt = np.bincount(Ps, minlength=n_src)
    width = max(int(cnt.max()), 1)
    M = -np.ones((n_src + 1, width), int)            # last row: sources not in the pool
    start = np.concatenate([[0], np.cumsum(cnt)])
    for s in np.unique(Ps):
        idx = order[start[s]:start[s + 1]]
        M[s, :len(idx)] = idx
    Mq = M[np.where(Qs >= 0, Qs, n_src)]
    valid = Mq >= 0
    B = m - valid.sum(1)
    out = np.empty(Qv.shape)
    for k in range(K):
        srt = np.sort(Pv[:, k])
        ge = m - np.searchsorted(srt, Qv[:, k], side="left")
        own_vals = np.where(valid, Pv[np.maximum(Mq, 0), k], -np.inf)
        own = (own_vals >= Qv[:, k][:, None]).sum(1)
        out[:, k] = (1 + ge - own) / (B + 1)
    return out


SETS = {"K8": list(range(8)), "K2": [3, 4]}       # all eight criteria / H_err + alpha_err


def run_test(Pv, Ps, Cv, Cs):
    mp_pool = pvalues(Pv, Ps, Pv, Ps).min(1)
    cand_t = [t for t in np.unique(mp_pool) if np.mean(mp_pool <= t) <= 0.05]
    thr = float(max(cand_t)) if cand_t else 0.0
    mp_c = pvalues(Pv, Ps, Cv, Cs).min(1)
    return thr, float(np.mean(mp_pool <= thr)), mp_c > thr


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for d_i, tag in enumerate(DATASETS):
        f = os.path.join("results", tag, "real_test_v3", "raw_rows.csv")
        if not os.path.exists(f):
            print(f"skip {tag}: {f} not found"); continue
        D = pd.read_csv(f)
        D["skey"] = D["source"].map(key)
        pool = D[D.role == "pool"].reset_index(drop=True)
        cand = D[D.role == "cand"].reset_index(drop=True)
        src = np.array(sorted(pool.skey.unique()))
        code = {s: i for i, s in enumerate(src)}
        Ps_all = pool.skey.map(code).to_numpy()
        Pv_all = pool[CRIT8].to_numpy(float)
        Cs = cand.skey.map(lambda s: code.get(s, -1)).to_numpy()
        Cv = cand[CRIT8].to_numpy(float)
        gen = cand.generator.to_numpy()
        # check against 12_real_test.py on the full pool
        thr, self_rej, acc = run_test(Pv_all, Ps_all, Cv, Cs)
        ref = pd.read_csv(os.path.join("results", tag, "real_test_v3", "pvalues.csv"))
        ref["skey"] = ref["source"].map(key)
        chk = cand[["skey", "generator", "rep"]].assign(acc=acc).merge(ref[["skey", "generator", "rep", "accept_test"]],
                                                                       on=["skey", "generator", "rep"])
        n_diff = int((chk.acc != chk.accept_test.astype(bool)).sum())
        print(f"{tag}: pool {len(src)} sources / {len(pool)} members, candidates {len(cand)}; "
              f"full-pool threshold {thr:.4f}, self-check {self_rej:.3f}; decisions differing from pvalues.csv: {n_diff}")
        sizes = [J for J in SIZES if J < len(src)] + [len(src)]
        for J in sizes:
            for r in range(1 if J == len(src) else N_SUB):
                rng = np.random.default_rng([23, d_i, J, r])
                sub = src if J == len(src) else rng.choice(src, J, replace=False)
                keep = np.isin(Ps_all, [code[s] for s in sub])
                rec = {"dataset": tag, "J": J, "full": J == len(src), "subset": r, "resolution": 1.0 / (2 * J - 1)}
                for nm, cols_k in SETS.items():
                    thr, self_rej, acc = run_test(Pv_all[keep][:, cols_k], Ps_all[keep], Cv[:, cols_k], Cs)
                    a = pd.Series(acc).groupby(gen).mean()
                    rec.update({f"{nm}_threshold": thr, f"{nm}_at_floor": thr <= 1.0 / (2 * J - 1) + 1e-12,
                                f"{nm}_no_threshold": thr == 0.0, f"{nm}_self_check": self_rej,
                                **{f"{nm}_acc[{g}]": v for g, v in a.items()}})
                    rec[f"{nm}_BA"] = (rec[f"{nm}_acc[REAL-ctrl]"] + (2 - rec[f"{nm}_acc[IID]"] - rec[f"{nm}_acc[SEAS-IID]"]) / 2) / 2
                rows.append(rec)
            print(f"  J = {J}: done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "subsets.csv"), index=False)
    cols = [c for c in R.columns if c.startswith(("K8_", "K2_"))]
    R.groupby(["dataset", "J"])[cols].median().to_csv(os.path.join(OUT, "by_size.csv"))
    with open(os.path.join(OUT, "summary_limited_real_data.txt"), "w", encoding="utf-8") as fh:
        pd.set_option("display.width", 250)
        for tag in R.dataset.unique():
            for nm, label in [("K8", "eight criteria (frozen test)"), ("K2", "H_err + alpha_err")]:
                T = R[R.dataset == tag].groupby("J")
                tab = pd.DataFrame({
                    "no_threshold": T[f"{nm}_no_threshold"].mean(),
                    "self_check": T[f"{nm}_self_check"].median(),
                    "REALctrl_acc": T[f"{nm}_acc[REAL-ctrl]"].median(),
                    "IID_rej": 1 - T[f"{nm}_acc[IID]"].median(),
                    "SEASIID_rej": 1 - T[f"{nm}_acc[SEAS-IID]"].median(),
                    "BA_median": T[f"{nm}_BA"].median(),
                    "BA_q10": T[f"{nm}_BA"].quantile(0.1),
                    "BA_q90": T[f"{nm}_BA"].quantile(0.9)})
                fh.write(f"=== {tag}, {label} (100 random pools per size; last row = full pool)\n{tab.round(3).to_string()}\n\n")
    print(open(os.path.join(OUT, "summary_limited_real_data.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    sys.exit(main())
