"""Major revision of Paper 1 (supervisor's review, 9 Dec 2026): Proposition 1 on non-stationary series.

Pre-specified 9 Dec 2026, before any run.
Part A, simulation (known truth). x_t = 1 + 0.3 g_t with g fGn(H), H in {0.7, 0.8, 0.9}, 40 weeks of
10-min intervals, and five non-stationary variants:
    stationary   none
    shifts       piecewise-constant level, jumps N(0, 0.15^2) at Poisson times (one per four weeks)
    trend        linear trend of +30 % of the mean over the record
    variance     standard deviation of g doubled in the second half
    cycle        daily cycle of amplitude 0.3 whose amplitude grows linearly to 0.6
    walk         added Gaussian random walk with increment s.d. 0.002 (an integrated, H > 1 component)
For every variant and H, 100 replicates; within each replicate the paper's empirical check is run
(disjoint windows of 1-70 days, RSE across windows of the window mean load and of the mean backlog of a
queue with c = mean(x)/0.7, slope of log RSE on log n). Prediction of Proposition 1: h - 1 with h
estimated by DFA-1, DFA-2 and the wavelet estimator on the whole series (capped at 0.99).
Reported: median implied h = 1 + slope versus median estimated h, and the ratio of the observed RSE at
70 days to the RSE predicted by Proposition 1 from the 1-day RSE (ratio > 1: Proposition 1 optimistic).
Part B, real data: for every dataset, the same comparison on the 20 test series, using the slopes of
13_horizon_check.py recomputed here, with h estimated by DFA-1, DFA-2 and wavelets on the
deseasonalised log series and on the backlog series.

    python 19_horizon_nonstationary.py --part A
    python 19_horizon_nonstationary.py --part B --data data/geant.npz
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
from trafficfid.generators import fgn
from trafficfid.estimators import hurst_dfa, hurst_wavelet

SPD = 144
DAYS = [1, 2, 4, 7, 14, 28, 70]
VARIANTS = ["stationary", "shifts", "trend", "variance", "cycle", "walk"]


def backlog_means(w, c):
    out = []
    for v in w:
        b, s = 0.0, 0.0
        for a in v:
            b = b + a - c
            if b < 0:
                b = 0.0
            s += b
        out.append(s / len(v))
    return np.array(out)


def backlog_series(x, c):
    b = np.empty(len(x)); v = 0.0
    for t, a in enumerate(x):
        v = max(0.0, v + a - c); b[t] = v
    return b


def check(x, spd, days):
    c = x.mean() / 0.7
    rm, rb = [], []
    for d in days:
        n = d * spd
        k = len(x) // n
        w = x[:k * n].reshape(k, n)
        m = w.mean(1)
        q = backlog_means(w, c)
        rm.append(m.std(ddof=1) / m.mean())
        rb.append(q.std(ddof=1) / max(q.mean(), 1e-12))
    ld = np.log(days)
    return np.polyfit(ld, np.log(rm), 1)[0], np.polyfit(ld, np.log(rb), 1)[0], np.array(rm), np.array(rb)


def est_h(r):
    return {"h_dfa1": hurst_dfa(r, 1), "h_dfa2": hurst_dfa(r, 2), "h_wav": hurst_wavelet(r)}


def simulate(variant, H, rng, n):
    g = fgn(n, H, rng)
    t = np.arange(n)
    x = 1 + 0.3 * g
    if variant == "shifts":
        jumps = rng.random(n) < 1 / (4 * 7 * SPD)
        x = x + np.cumsum(jumps * rng.normal(0, 0.15, n))
    elif variant == "trend":
        x = x + 0.3 * t / n
    elif variant == "variance":
        x = 1 + 0.3 * g * np.where(t >= n // 2, 2.0, 1.0)
    elif variant == "cycle":
        x = x + (0.3 + 0.3 * t / n) * np.sin(2 * np.pi * t / SPD)
    elif variant == "walk":
        x = x + np.cumsum(rng.normal(0, 0.002, n))
    return np.maximum(x, 0.01)


def part_a(out, reps):
    rows = []
    n = 40 * 7 * SPD
    for v in VARIANTS:
        for H in (0.7, 0.8, 0.9):
            for r in range(reps):
                rng = np.random.default_rng([41, VARIANTS.index(v), int(H * 10), r])
                x = simulate(v, H, rng, n)
                sm, sb, rm, rb = check(x, SPD, DAYS)
                e = est_h(x - x.mean())
                eb = est_h(backlog_series(x, x.mean() / 0.7))
                row = {"variant": v, "H": H, "rep": r, "slope_mean": sm, "slope_backlog": sb,
                       **e, **{k + "_backlog": val for k, val in eb.items()}}
                for k in ("h_dfa1", "h_dfa2", "h_wav"):           # RSE at 70 days predicted from the 1-day RSE
                    h = min(e[k], 0.99)
                    row[f"ratio70_mean[{k}]"] = rm[-1] / (rm[0] * (DAYS[-1] / DAYS[0]) ** (h - 1))
                    hb = min(eb[k], 0.99)
                    row[f"ratio70_backlog[{k}]"] = rb[-1] / (rb[0] * (DAYS[-1] / DAYS[0]) ** (hb - 1))
                rows.append(row)
        print(f"  {v} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "simulation_rows.csv"), index=False)
    g = df.groupby(["variant", "H"])
    S = pd.DataFrame({"implied_h_mean": 1 + g.slope_mean.median(), "h_dfa1": g.h_dfa1.median(), "h_dfa2": g.h_dfa2.median(),
                      "h_wav": g.h_wav.median(), "implied_h_backlog": 1 + g.slope_backlog.median(),
                      "h_dfa2_backlog": g.h_dfa2_backlog.median(),
                      "ratio70_mean[dfa2]": g["ratio70_mean[h_dfa2]"].median(),
                      "ratio70_backlog[dfa2]": g["ratio70_backlog[h_dfa2]"].median(),
                      "share_ratio_mean>1[dfa2]": g["ratio70_mean[h_dfa2]"].apply(lambda s: (s > 1).mean())})
    S = S.reindex(VARIANTS, level=0)
    S.to_csv(os.path.join(out, "simulation_summary.csv"))
    with open(os.path.join(out, "summary_part_a.txt"), "w") as f:
        pd.set_option("display.width", 250)
        f.write(S.round(3).to_string() + "\n")
    print(S.round(3).to_string())


def part_b(path, out):
    from trafficfid.data import load
    from trafficfid.config import SLOTS_PER_DAY, N_WEEKS
    from trafficfid import series_criteria as sc
    X, names = load(path)
    days = [d for d in DAYS if d * 4 <= N_WEEKS * 7]
    rows = []
    for s, x in enumerate(X):
        sm, sb, rm, rb = check(x, SLOTS_PER_DAY, days)
        e = est_h(sc.deseasonalised_log(x))
        eb = est_h(backlog_series(x, x.mean() / 0.7))
        row = {"series": s, "slope_mean": sm, "slope_backlog": sb, **e, **{k + "_backlog": val for k, val in eb.items()}}
        for k in ("h_dfa1", "h_dfa2", "h_wav"):
            h = min(e[k], 0.99); hb = min(eb[k], 0.99)
            row[f"ratio_long_mean[{k}]"] = rm[-1] / (rm[0] * (days[-1] / days[0]) ** (h - 1))
            row[f"ratio_long_backlog[{k}]"] = rb[-1] / (rb[0] * (days[-1] / days[0]) ** (hb - 1))
        rows.append(row)
    df = pd.DataFrame(rows)
    tag = os.path.splitext(os.path.basename(path))[0]
    df.to_csv(os.path.join(out, f"real_{tag}.csv"), index=False)
    med = df.median(numeric_only=True)
    s = (f"{tag}: implied h (mean) {1 + med.slope_mean:.2f}, implied h (backlog) {1 + med.slope_backlog:.2f}; "
         f"H of deseasonalised log series: DFA-1 {med.h_dfa1:.2f}, DFA-2 {med.h_dfa2:.2f}, wavelet {med.h_wav:.2f}; "
         f"h of backlog: DFA-2 {med.h_dfa2_backlog:.2f}; observed/predicted RSE at the longest window "
         f"(mean, DFA-2 capped at 0.99) {med['ratio_long_mean[h_dfa2]']:.2f}, (backlog) {med['ratio_long_backlog[h_dfa2]']:.2f}\n")
    with open(os.path.join(out, "summary_part_b.txt"), "a") as f:
        f.write(s)
    print(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B"], required=True)
    ap.add_argument("--data")
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    out = os.path.join("results", "horizon_nonstationary")
    os.makedirs(out, exist_ok=True)
    if a.part == "A":
        part_a(out, a.reps)
    else:
        part_b(a.data, out)


if __name__ == "__main__":
    main()
