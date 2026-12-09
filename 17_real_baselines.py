"""Major revision of Paper 1 (supervisor's review, 9 Dec 2026): baselines, estimator variants and
queueing (QoS) statistics on real data, for the same pool members and candidates as 12_real_test.py.

Pre-specified 9 Dec 2026, before any run:
  * items are exactly those of 12_real_test.py: for every pool source, its two disjoint training
    blocks against its own reference period; for every test source, the real control period and the
    three series of every generator in results/<tag>/synthetic/ (including DGAN-long, if present);
  * for every item the statistics of trafficfid/baselines.py are computed against the reference of
    its own source (H estimators alone, Hill index with the top 1 % and 5 %, multi-scale MMD,
    classifier two-sample tests), and the QoS statistics of a utilisation-matched fluid queue
    (rho = 0.5, 0.7, 0.9: mean and 99th-percentile backlog, overflow probability of a one-hour buffer);
    the QoS statistics and the H and alpha estimates of every reference period are stored as role "ref";
  * the criteria of the proposed test and the published metrics are NOT recomputed; they are read
    from results/<tag>/real_test_v3/raw_rows.csv by 18_revision_analysis.py;
  * random stream of the extra statistics: default_rng([31, seed]) with the seed of 12_real_test.py
    (100000 + j for pool source j, s for test source s).

    python 17_real_baselines.py --data data/cesnet_institutions.npz --workers 4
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
from trafficfid.config import WEEK, EVAL_WEEKS, ALL_GENERATORS
from trafficfid.data import load, split
from trafficfid import baselines as bl

_G = {}


def _init(data_path, root):
    X, names = load(data_path)
    pool_path = data_path.replace(".npz", "_pool.npz")
    XP, pnames = load(pool_path) if os.path.exists(pool_path) else (X, names)
    gens = {g: np.load(os.path.join(root, "synthetic", f"{g}.npz"))["Y"] for g in ALL_GENERATORS
            if os.path.exists(os.path.join(root, "synthetic", f"{g}.npz"))}
    _G.update(X=X, names=names, XP=XP, pnames=pnames, gens=gens)


def work(job):
    role, idx, gen_list, with_ref, with_ctrl = job
    n = EVAL_WEEKS * WEEK
    if role == "pool":
        x, name, seed = _G["XP"][idx], str(_G["pnames"][idx]), 100000 + idx
    else:
        x, name, seed = _G["X"][idx], str(_G["names"][idx]), idx
    p = split(x)
    ref = p["ref"]
    rng = np.random.default_rng([31, seed])
    rx = bl.reference_extra(ref, rng)
    out = []
    if with_ref:
        est = {f"est_{k}": rx[k] for k in list(bl.H_VARIANTS) + list(bl.HILL_FRACS)}
        est["est_H_consensus"] = float(np.median([rx["H_dfa"], rx["H_wavelet"]]))
        est["est_alpha_k2"] = float(bl.hill(np.asarray(ref, float), frac=0.02))
        out.append({"role": "ref", "source": name, "generator": "REF", "rep": 0, **bl.qos(ref), **est})
    if role == "pool":
        items = [("POOL", b, p["train"][b * n:(b + 1) * n]) for b in range(len(p["train"]) // n)]
    else:
        items = ([("REAL-ctrl", 0, p["ctrl"])] if with_ctrl else []) + \
                [(g, r, _G["gens"][g][idx, r].astype(float)) for g in gen_list for r in range(_G["gens"][g].shape[1])]
    for k, (g, r, y) in enumerate(items):
        y = np.clip(np.nan_to_num(y, nan=0, posinf=100 * ref.max()), 0, 100 * ref.max())
        out.append({"role": "pool" if role == "pool" else "cand", "source": name, "generator": g, "rep": r,
                    **bl.extra_errors(y, rx, rng, seed=k), **bl.qos(y)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    tag = os.path.splitext(os.path.basename(a.data))[0]
    root = os.path.join("results", tag)
    out = os.path.join(root, "real_baselines")
    os.makedirs(out, exist_ok=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("bench", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_defect_benchmark.py"))
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    sys.stdout = bench.Tee(os.path.join("logs", f"17_real_baselines_{tag}.log"))
    _init(a.data, root)
    f_rows = os.path.join(out, "rows.csv")
    done = pd.read_csv(f_rows, dtype={"source": str}) if os.path.exists(f_rows) else pd.DataFrame(columns=["role", "source", "generator"])
    have = set(zip(done.role, done.source.astype(str), done.generator))
    jobs = []
    for j in range(len(_G["XP"])):
        nm = str(_G["pnames"][j])
        if ("pool", nm, "POOL") not in have:
            jobs.append(("pool", j, [], ("ref", nm, "REF") not in have, False))
    for s in range(len(_G["X"])):
        nm = str(_G["names"][s])
        new_g = [g for g in _G["gens"] if ("cand", nm, g) not in have]
        ctrl = ("cand", nm, "REAL-ctrl") not in have
        if new_g or ctrl:
            jobs.append(("cand", s, new_g, ("ref", nm, "REF") not in have, ctrl))
    print(f"=== {time.ctime()}  {a.data}  pool {len(_G['XP'])}  test {len(_G['X'])}  generators {list(_G['gens'])}  "
          f"jobs {len(jobs)}  workers {a.workers}")
    t0 = time.time()
    rows = done.to_dict("records")
    def save():
        pd.DataFrame(rows).to_csv(f_rows, index=False)
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers, initializer=_init, initargs=(a.data, root)) as pool:
            for k, res in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
                rows += res
                if k % 50 == 49 or k == len(jobs) - 1:
                    save()
                    print(f"  {k + 1}/{len(jobs)} sources, {(time.time() - t0) / 60:.1f} min", flush=True)
    else:
        for k, j in enumerate(jobs):
            rows += work(j)
            if k % 50 == 49 or k == len(jobs) - 1:
                save()
                print(f"  {k + 1}/{len(jobs)} sources, {(time.time() - t0) / 60:.1f} min", flush=True)
    save()
    print(f"=== finished {time.ctime()}, {(time.time() - t0) / 60:.1f} min, {len(rows)} rows")


if __name__ == "__main__":
    main()
