"""Paper 1, additional confirmation dataset (pre-specified 15 Dec 2026, before any generator was run on it):
network traffic of data-center hosts.

Data: Ilager, Toosi, Jha, Brandic, Buyya, "A data-driven analysis of a cloud data center: Statistical
characterization of workload, energy and temperature", UCC 2023 (doi 10.1145/3603166.3632137); Zenodo
10.5281/zenodo.10069401, file dataset1_combined.csv: 10-minute records of the hosts of a research cloud of the
University of Melbourne, October 2018 - June 2019. Dataset 2 of the same release covers only five months
(19 complete weeks) and a different host type; it is not used, so that every source covers the same period.

    python 22_get_ilager.py --csv ../paper2_experiments/data/ilager/dataset1_combined.csv

Series: inbound + outbound network traffic of a host (Network_RX + Network_TX, kbit/s, 10-minute means), on the
regular 10-minute grid from the first record; slots without a record are 0 before the rules below.
Selection and cleaning: the rule of 14_get_confirmation.py (complete weeks only; slots in which more than half of
the series are zero are outages and are interpolated; series with at most 1 % zero slots; the 20 with the largest
mean are the test sources and all eligible series are the null pool), with one exception decided on the raw data
before any generator was run: the glitch rule (slots above 100 x the series median are counter artefacts and are
interpolated) is not applied. In GEANT it removed isolated counter errors of 1e3-1e6 x the median; in these host
series the slots above 100 x the median are physical transfers: they occur in runs of several slots, cover a
median 1.7 % of the slots of a host, and carry a median 44 % of its volume, so interpolating them would remove the
bursts that the test must judge. --glitch_rule on reproduces the unchanged rule for a sensitivity check.
Output: data/ilager_hosts.npz and data/ilager_hosts_pool.npz (X, names, slots_per_day, n_weeks, feature).
Log: logs/22_ilager_hosts.log
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd

SPD = 144
FEATURE = "network_rx_tx_kbps"
TAG = "ilager_hosts"


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join("..", "paper2_experiments", "data", "ilager", "dataset1_combined.csv"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max_zero_frac", type=float, default=0.01)
    ap.add_argument("--glitch_rule", choices=["off", "on"], default="off")
    a = ap.parse_args()
    global TAG
    if a.glitch_rule == "on":
        TAG = TAG + "_glitch"
    sys.stdout = Tee(os.path.join("logs", f"22_{TAG}.log"))
    d = pd.read_csv(a.csv, usecols=["Series", "Time", "Network_RX", "Network_TX"])
    d["Series"] = d["Series"].astype(str).str.strip()
    d["Time"] = pd.to_datetime(d["Time"]).dt.floor("10min")
    d["v"] = d["Network_RX"] + d["Network_TX"]
    d = d.groupby(["Series", "Time"])["v"].mean().reset_index()
    hosts = np.array(sorted(d.Series.unique()))
    grid = pd.date_range(d.Time.min(), d.Time.max(), freq="10min")
    X = np.zeros((len(hosts), len(grid)))
    hi = pd.Index(hosts).get_indexer(d.Series); ti = grid.get_indexer(d.Time)
    v = np.nan_to_num(d["v"].to_numpy(float), nan=0.0)
    X[hi, ti] = v
    print(f"{len(hosts)} hosts, {len(grid)} slots from {grid[0]} to {grid[-1]}")
    week = 7 * SPD
    n_weeks = X.shape[1] // week
    X = X[:, :n_weeks * week]
    z0 = (X <= 0).mean(1)
    print(f"zero share per series before outage handling: median {np.median(z0):.3f}, 10% {np.quantile(z0, .1):.3f}, "
          f"90% {np.quantile(z0, .9):.3f}")
    outage = (X <= 0).mean(0) > 0.5
    print(f"outage slots (>50 % of series zero): {outage.sum()} of {X.shape[1]} ({outage.mean():.2%})")
    t = np.arange(X.shape[1])
    if outage.any() and (~outage).sum() > 2:
        for i in range(len(X)):
            X[i, outage] = np.interp(t[outage], t[~outage], X[i, ~outage])
    n_glitch = 0
    for i in (range(len(X)) if a.glitch_rule == "on" else []):
        med = np.median(X[i][X[i] > 0]) if (X[i] > 0).any() else 0.0
        bad = X[i] > 100 * med if med > 0 else np.zeros(X.shape[1], bool)
        if bad.any() and (~bad).sum() > 2:
            X[i, bad] = np.interp(t[bad], t[~bad], X[i, ~bad])
            n_glitch += int(bad.sum())
    big = np.array([(x > 100 * np.median(x[x > 0])).mean() for x in X])
    share = np.array([x[x > 100 * np.median(x[x > 0])].sum() / x.sum() for x in X])
    print(f"slots above 100 x median: median share {np.median(big):.4f} of slots, {np.median(share):.3f} of volume")
    print(f"glitch rule {a.glitch_rule}: {n_glitch} slots interpolated in {len(X)} series")
    zero = (X <= 0).mean(1)
    print(f"zero share after: median {np.median(zero):.3f}, 10% {np.quantile(zero, .1):.3f}, 90% {np.quantile(zero, .9):.3f}")
    keep = np.where(zero <= a.max_zero_frac)[0]
    print(f"{len(X)} series -> {n_weeks} complete weeks; {len(keep)} series with <= {a.max_zero_frac:.0%} zeros")
    keep = keep[np.argsort(-X[keep].mean(1))]
    if len(keep) < 10:
        print(f"ERROR: only {len(keep)} eligible series; nothing written"); sys.exit(1)
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(os.path.join("data", f"{TAG}_pool.npz"), X=X[keep], names=hosts[keep], slots_per_day=SPD,
                        n_weeks=n_weeks, feature=FEATURE)
    print(f"written data/{TAG}_pool.npz with all {len(keep)} eligible series (null pool of 12_real_test.py)")
    sel = keep[:a.n]
    np.savez_compressed(os.path.join("data", f"{TAG}.npz"), X=X[sel], names=hosts[sel], slots_per_day=SPD,
                        n_weeks=n_weeks, feature=FEATURE)
    q = n_weeks // 4
    print(f"written data/{TAG}.npz: {X[sel].shape}, {SPD} slots/day, {n_weeks} weeks "
          f"(train weeks 1-{2 * q}, reference {2 * q + 1}-{3 * q}, control {3 * q + 1}-{4 * q})")
    for nm, x in zip(hosts[sel], X[sel]):
        print(f"  {nm:>12}: mean {x.mean():.3e}, zeros {(x <= 0).mean():.3%}")


if __name__ == "__main__":
    main()
