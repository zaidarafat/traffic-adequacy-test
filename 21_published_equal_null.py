"""Major revision of Paper 1 (supervisor's review, 9 Dec 2026): published metrics on the benchmark under the
same conditions as the proposed test (same null size).

Pre-specified 9 Dec 2026, before any run:
  * the twins, references and defective candidates are exactly those of 06_defect_benchmark.py (v2), obtained
    by replaying its random stream (as in 16_benchmark_baselines.py);
  * the published metrics (discriminative, predictive, Context-FID, precision, recall, authenticity; settings
    "full" of trafficfid/published_metrics.py) get N0 = 199 independent twin samples as null, the null size of
    the proposed test, instead of 39; their own random stream is default_rng([37, series]);
  * run on the first 10 twins of a dataset and the first 3 replicates of every (defect, severity), as in v2;
  * reject if p <= 0.05; the proposed test is evaluated on the same candidates from the stored criteria.

    python 21_published_equal_null.py --data data/cesnet_institutions.npz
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
from trafficfid.config import WEEK, EVAL_WEEKS
from trafficfid.data import load, split
from trafficfid import series_criteria as sc
from trafficfid.twin import Twin, DEFECTS, SEVERITIES

import importlib.util
_spec = importlib.util.spec_from_file_location("bench", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_defect_benchmark.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)
N0, R, RP, NSER, N0P = 199, 10, 3, 10, 199


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true", help="pipeline test only (tiny settings)")
    a = ap.parse_args()
    global N0P, RP, NSER
    if a.smoke:
        N0P, RP, NSER = 3, 1, 1
    import torch
    from trafficfid import published_metrics as pm
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    PC = pm.SETTINGS["quick" if a.smoke else "full"]
    tag = os.path.splitext(os.path.basename(a.data))[0]
    root = os.path.join("results", tag, "benchmark_published_n199" + ("_smoke" if a.smoke else ""))
    os.makedirs(root, exist_ok=True)
    sys.stdout = bench.Tee(os.path.join("logs", f"21_published_equal_null_{tag}.log"))
    X, names = load(a.data)
    n = EVAL_WEEKS * WEEK
    print(f"=== {time.ctime()}  {a.data}  device {dev}  null {N0P}  twins {NSER}  replicates {RP}")
    t0 = time.time()
    for s in range(min(NSER, len(X))):
        f_rows = os.path.join(root, f"rows_series{s:02d}.csv")
        if os.path.exists(f_rows):
            print(f"  series {s + 1}: exists"); continue
        rng = np.random.default_rng([11, s])                 # replay of v2
        tw = Twin(split(X[s])["train"])
        ttrain = tw.make_train(rng)
        ref = tw.sample(n, rng)
        rs = sc.reference_stats(ref, rng=rng)
        rs["prof"] = sc.tow_profile(ref)
        vt_ref = sc.vt_curve(ref)
        for _ in range(N0):
            bench.our_errors(tw.sample(n, rng), ref, rs, vt_ref, rng)
        cands = []
        for d in DEFECTS:
            for sev in SEVERITIES:
                for r in range(R):
                    y = tw.sample(n, rng, d, sev)
                    bench.our_errors(y, ref, rs, vt_ref, rng)
                    if r < RP:
                        cands.append((d, sev, r, y))
        rng2 = np.random.default_rng([37, s])
        lmu, lsd = np.log1p(ref).mean(), np.log1p(ref).std() + 1e-12
        z = lambda v: (np.log1p(np.maximum(v, 0)) - lmu) / lsd
        enc = pm.train_encoder(z(ttrain), PC["enc_steps"], dev, seed=s)
        w_ref = pm.windows(z(ref), PC["n_win"], rng2)
        e_ref = pm.embed(enc, w_ref, dev)
        e_tr = pm.embed(enc, pm.windows(z(ttrain), PC["n_win"], rng2), dev)

        def pub(y, seed):
            w = pm.windows(z(y), PC["n_win"], rng2)
            e = pm.embed(enc, w, dev)
            pr, rc = pm.precision_recall(e_ref, e)
            return {"discriminative": pm.discriminative(w_ref, w, PC["clf_steps"], dev, seed),
                    "predictive": pm.predictive(w_ref, w, PC["clf_steps"], dev, seed),
                    "context_fid": pm.frechet(e_ref, e), "precision": pr, "recall": rc,
                    "authenticity": pm.authenticity(e_tr, e)}
        pnull = [pub(tw.sample(n, rng2), 1000 + i) for i in range(N0P)]
        pd.DataFrame(pnull).to_csv(os.path.join(root, f"null_series{s:02d}.csv"), index=False)
        rows = []
        for (d, sev, r, y) in cands:
            v = pub(y, r)
            row = {"series": s, "defect": d, "severity": sev, "rep": r}
            for m, val in v.items():
                row[m] = val
                row[f"p_{m}"] = bench.pval(val, [o[m] for o in pnull], larger_is_worse=not pm.HIGHER_IS_BETTER[m])
            rows.append(row)
        pd.DataFrame(rows).to_csv(f_rows, index=False)
        print(f"  series {s + 1}/{NSER}: {len(rows)} candidates, {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"=== finished {time.ctime()}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
