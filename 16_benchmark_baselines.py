"""Major revision of Paper 1 (supervisor's review, 9 Dec 2026): stronger baselines on the
defect-injection benchmark under the same conditions as the proposed test.

Pre-specified 9 Dec 2026, before any run:
  * the twins, references, null samples and defective candidates are EXACTLY those of
    06_defect_benchmark.py (benchmark v2): the same random stream is replayed, and the stored
    criteria of v2 are checked against the replayed ones (column check_max_abs_diff);
  * every new baseline gets the same null as the proposed test (N0 = 199 twin samples), the same
    candidates (8 defects x 7 severities x 10 replicates) and the same rule (reject if p <= 0.05):
      H_whittle, H_wavelet, H_dfa  |dH| with one estimator alone ("H only" tests)
      MSMMD                        multi-scale MMD, Bonferroni min-p over the scales of trafficfid/baselines.py
      C2ST_LR, C2ST_GB             classifier two-sample tests on one-day windows (logistic regression,
                                   gradient boosting; 5-fold cross-validated accuracy)
  * the extra statistics use their own random stream (default_rng([29, series])), so the replayed
    stream of v2 is not changed;
  * sensitivity of the proposed test to the estimators (Holm over 8 criteria with H_err replaced by
    one estimator, or alpha_err replaced by the Hill index with the top 1 % or 5 %);
  * estimator accuracy on known truth: H estimates of every null sample against the Hurst exponent
    of the twin (fGn input), per estimator (file h_truth.csv);
  * equal-conditions comparison with the published metrics: the proposed test recomputed with the
    first 39 null samples, on the 10 series and 3 replicates on which the published metrics were run
    (columns p_Holm8_n39).

    python 16_benchmark_baselines.py --data data/cesnet_institutions.npz --workers 4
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
from trafficfid.config import WEEK, EVAL_WEEKS
from trafficfid.data import load, split
from trafficfid import series_criteria as sc
from trafficfid import baselines as bl
from trafficfid.twin import Twin, DEFECTS, SEVERITIES
from trafficfid.series_criteria import deseasonalised_log

import importlib.util
_spec = importlib.util.spec_from_file_location("bench", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_defect_benchmark.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)
CRIT8, our_errors, pval, Tee = bench.CRIT8, bench.our_errors, bench.pval, bench.Tee
N0, R, N0P, RP, NPUB = 199, 10, 39, 3, 10


def holm(ps):
    return min(1.0, len(ps) * min(ps))


def run_series(args):
    path, s, root = args
    f_rows = os.path.join(root, f"rows_series{s:02d}.csv")
    if os.path.exists(f_rows):
        return f"series {s + 1}: exists"
    X, names = load(path)
    x = X[s]
    n = EVAL_WEEKS * WEEK
    t0 = time.time()
    # ---------------- replay of 06_defect_benchmark.py (v2), identical random stream
    rng = np.random.default_rng([11, s])
    tw = Twin(split(x)["train"])
    tw.make_train(rng)
    ref = tw.sample(n, rng)
    rs = sc.reference_stats(ref, rng=rng)
    rs["prof"] = sc.tow_profile(ref)
    vt_ref = sc.vt_curve(ref)
    null_y, null_e = [], []
    for _ in range(N0):
        y = tw.sample(n, rng)
        null_y.append(y)
        null_e.append(our_errors(y, ref, rs, vt_ref, rng))
    cands = []
    for d in DEFECTS:
        for sev in SEVERITIES:
            for r in range(R):
                y = tw.sample(n, rng, d, sev)
                cands.append({"defect": d, "severity": sev, "rep": r, "y": y, "e": our_errors(y, ref, rs, vt_ref, rng)})
    # ---------------- extra statistics (own stream)
    rng2 = np.random.default_rng([29, s])
    rx = bl.reference_extra(ref, rng2)
    null_x = [bl.extra_errors(y, rx, rng2, seed=1000 + i) for i, y in enumerate(null_y)]
    truth = []
    for i, y in enumerate(null_y):
        r = deseasonalised_log(y)
        truth.append({"series": s, "null": i, "H_twin": tw.H, **{k: f(r) for k, f in bl.H_VARIANTS.items()},
                      "H_consensus": float(np.median([bl.hurst_dfa(r), bl.hurst_wavelet(r)]))})
    pd.DataFrame(truth).to_csv(os.path.join(root, f"h_truth_series{s:02d}.csv"), index=False)
    # null of all statistics, kept for later re-analysis
    pd.DataFrame([{**e, **xx} for e, xx in zip(null_e, null_x)]).to_csv(os.path.join(root, f"null_series{s:02d}.csv"), index=False)
    rows = []
    for k, c in enumerate(cands):
        e, xx = c["e"], bl.extra_errors(c["y"], rx, rng2, seed=k)
        row = {"series": s, "defect": c["defect"], "severity": c["severity"], "rep": c["rep"]}
        ps = {}
        for m in CRIT8 + bl.EXTRA:
            v = e[m] if m in e else xx[m]
            row[f"e_{m}"] = v
            ps[m] = pval(v, [o[m] for o in (null_e if m in e else null_x)])
            row[f"p_{m}"] = ps[m]
        row["p_Holm8"] = holm([ps[m] for m in CRIT8])
        row["p_MSMMD"] = holm([ps[f"MSMMD_{sc_}"] for sc_ in bl.MS_SCALES])
        for v in ["H_whittle_err", "H_wavelet_err", "H_dfa_err"]:
            row[f"p_Holm8_{v[:-4]}"] = holm([ps[m] if m != "H_err" else ps[v] for m in CRIT8])
        for v in ["alpha_k1_err", "alpha_k5_err"]:
            row[f"p_Holm8_{v[:-4]}"] = holm([ps[m] if m != "alpha_err" else ps[v] for m in CRIT8])
        if s < NPUB and c["rep"] < RP:            # equal conditions with the published metrics
            row["p_Holm8_n39"] = holm([pval(e[m], [o[m] for o in null_e[:N0P]]) for m in CRIT8])
        rows.append(row)
    df = pd.DataFrame(rows)
    # check of the replay against the stored v2 rows
    old = os.path.join(os.path.dirname(root), "benchmark_v2", f"rows_series{s:02d}.csv")
    if os.path.exists(old):
        o = pd.read_csv(old)
        diff = max(float(np.nanmax(np.abs(o[f"e_{m}"].values - df[f"e_{m}"].values))) for m in CRIT8)
        df["check_max_abs_diff"] = diff
    df.to_csv(f_rows, index=False)
    return f"series {s + 1}/{len(X)} ({names[s]}): {len(df)} candidates, replay check {df.get('check_max_abs_diff', pd.Series([np.nan])).iloc[0]:.2e}, {(time.time() - t0) / 60:.1f} min"


def summarise(root, data_tag):
    df = pd.concat([pd.read_csv(os.path.join(root, f)) for f in sorted(os.listdir(root)) if f.startswith("rows_series")])
    old_dir = os.path.join(os.path.dirname(root), "benchmark_v2")
    pub = ["discriminative", "predictive", "context_fid", "precision", "recall", "authenticity"]
    if os.path.exists(old_dir):          # p-values of the published metrics from v2 (same candidates)
        o = pd.concat([pd.read_csv(os.path.join(old_dir, f)) for f in sorted(os.listdir(old_dir)) if f.startswith("rows_series")])
        keep = ["series", "defect", "severity", "rep"] + [f"p_{m}" for m in pub if f"p_{m}" in o]
        df = df.merge(o[keep], on=["series", "defect", "severity", "rep"], how="left")
    df.to_csv(os.path.join(root, "all_rows.csv"), index=False)
    tests = ["Holm8", "H_err", "H_whittle_err", "H_wavelet_err", "H_dfa_err", "ACF_err", "MSMMD", "MMD_win",
             "C2ST_LR", "C2ST_GB", "Holm8_H_whittle", "Holm8_H_wavelet", "Holm8_H_dfa", "Holm8_alpha_k1", "Holm8_alpha_k5",
             "Holm8_n39"] + [m for m in pub if f"p_{m}" in df]
    P = []
    for t in tests:
        sub = df[df[f"p_{t}"].notna()]
        P.append((sub[f"p_{t}"] <= 0.05).groupby([sub.defect, sub.severity]).mean().rename(t))
    P = pd.concat(P, axis=1)
    P.to_csv(os.path.join(root, "power_by_defect_severity.csv"))
    t1 = P.xs(0.0, level="severity").mean().rename("type_I")
    mp = P.drop(index=0.0, level="severity").groupby(level="defect").mean()
    H = pd.concat([pd.read_csv(os.path.join(root, f)) for f in sorted(os.listdir(root)) if f.startswith("h_truth")])
    est = ["H_dfa", "H_wavelet", "H_whittle", "H_consensus"]
    bias = pd.DataFrame({e: {"bias": (H[e] - H.H_twin).mean(), "sd": (H[e] - H.H_twin).std(),
                             "rmse": np.sqrt(((H[e] - H.H_twin) ** 2).mean())} for e in est}).T
    with open(os.path.join(root, "summary_baselines_benchmark.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 250)
        f.write(f"{data_tag}: replay check (max |e_new - e_v2| over criteria) = {df.get('check_max_abs_diff', pd.Series([np.nan])).max():.2e}\n\n")
        f.write("Type I error (severity 0)\n" + t1.round(3).to_string() + "\n\n")
        f.write("Mean power over severities 0.1-1 by defect\n" + mp.T.round(2).to_string() + "\n\n")
        f.write("Mean power over all defects\n" + mp.mean().round(3).to_string() + "\n\n")
        f.write("Hurst estimators on known truth (null twin samples; H_twin = Hurst exponent of the fGn input)\n" + bias.round(3).to_string() + "\n")
    print(open(os.path.join(root, "summary_baselines_benchmark.txt"), encoding="utf-8").read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--series", type=int, nargs="*", default=None)
    a = ap.parse_args()
    tag = os.path.splitext(os.path.basename(a.data))[0]
    root = os.path.join("results", tag, "benchmark_baselines")
    os.makedirs(root, exist_ok=True)
    sys.stdout = Tee(os.path.join("logs", f"16_benchmark_baselines_{tag}.log"))
    X, names = load(a.data)
    todo = a.series if a.series is not None else list(range(len(X)))
    print(f"=== {time.ctime()}  {a.data}  {len(todo)} series  workers {a.workers}")
    t0 = time.time()
    jobs = [(a.data, s, root) for s in todo]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for msg in pool.imap_unordered(run_series, jobs):
                print(f"  {msg}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    else:
        for j in jobs:
            print(f"  {run_series(j)}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    if a.series is None:
        summarise(root, tag)
    print(f"=== finished {time.ctime()}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
