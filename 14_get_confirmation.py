"""Paper 1, confirmation data: export other public traffic datasets (cesnet-tszoo) in the same
format as data/cesnet_institutions.npz, with the sampling interval and length stored in the file.

    python 14_get_confirmation.py --dataset cesnet_subnets      # CESNET-TimeSeries24, institution subnets, 10 min
    python 14_get_confirmation.py --dataset geant               # GEANT node-to-node, 15 min
    python 14_get_confirmation.py --dataset abilene             # Abilene node-to-node, 10 min
    python 14_get_confirmation.py --dataset telecom_italia      # Telecom Italia (Milan), 10 min

Selection rule, identical for every dataset and fixed before any confirmation run (8 Nov 2026):
complete weeks only; series with at most 1 % zero slots; the 20 with the largest mean.
Added after the first GEANT export (no series passed): slots in which more than half of all series
are zero are measurement outages and are interpolated in every series before the zero filter.
Added after the first full GEANT run (its horizon check showed one slot dominating every series):
single slots above 100 x the series median are counter artefacts and are interpolated. Both rules
apply to every confirmation dataset and leave CESNET unchanged.
Output: data/<dataset>.npz with X, names, slots_per_day, n_weeks, feature. Log: logs/14_<dataset>.log
"""
import argparse
import os
import sys
import numpy as np

SPECS = {
    "cesnet_subnets": dict(db="CESNET_TimeSeries24", kw=dict(source_type="institution_subnets", aggregation="10_minutes"),
                           spd=144, prefer=["n_bytes"]),
    "geant": dict(db="GEANT", kw=dict(subset="node2node", aggregation="15_minutes"), spd=96,
                  prefer=["bandwidth", "kbps"]),
    "abilene": dict(db="Abilene", kw=dict(subset="node2node", aggregation="10_minutes"), spd=144,
                    prefer=["realod", "real"]),
    "telecom_italia": dict(db="TelecomItalia", kw=dict(aggregation="10_minutes"), spd=144,
                           prefer=["internet", "traffic"]),
}


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


def make_cfg(TimeBasedConfig, ts_ids, feats):
    return TimeBasedConfig(ts_ids=ts_ids, train_time_period=1.0, features_to_take=feats, default_values=0,
                           include_time=True, include_ts_id=True, train_workers=0, val_workers=0, test_workers=0,
                           all_workers=0, init_workers=0, nan_threshold=1.0, random_state=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(SPECS))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--data_root", default="tszoo_data")
    ap.add_argument("--max_zero_frac", type=float, default=0.01)
    ap.add_argument("--feature", default=None, help="override the automatic feature choice")
    a = ap.parse_args()
    sys.stdout = Tee(f"logs/14_{a.dataset}.log")
    sp = SPECS[a.dataset]
    import cesnet_tszoo.datasets as dbs
    from cesnet_tszoo.configs import TimeBasedConfig
    DB = getattr(dbs, sp["db"])
    print(f"Opening / downloading {sp['db']} {sp['kw']} ...")
    ds = DB.get_dataset(a.data_root, dataset_type="time_based", display_details=True, **sp["kw"])

    # pass 1: read the column names on two series
    ds.set_dataset_config_and_initialize(make_cfg(TimeBasedConfig, 2, "all"), workers=0)
    cols = list(ds.get_train_df(workers=0).columns)
    print("columns:", cols)
    id_col = [c for c in cols if c.lower() not in ("id_time", "time") and "id" in c.lower() and "time" not in c.lower()][0]
    feats = [c for c in cols if c not in (id_col, "id_time", "time")]
    feat = a.feature or next((c for p in sp["prefer"] for c in feats if p in c.lower()), feats[0])
    print(f"id column: {id_col}; feature used: {feat}")

    # pass 2: the chosen feature for all series
    ds.set_dataset_config_and_initialize(make_cfg(TimeBasedConfig, 1.0, [feat]), workers=0)
    df = ds.get_train_df(workers=0)
    tcol = "id_time" if "id_time" in df.columns else [c for c in df.columns if "time" in c.lower()][0]
    week = 7 * sp["spd"]
    rows, names = [], []
    for sid, g in df.groupby(id_col):
        x = np.nan_to_num(g.sort_values(tcol)[feat].to_numpy(float), nan=0.0)
        rows.append(x); names.append(str(sid))
    T = min(len(r) for r in rows)
    n_weeks = T // week
    if n_weeks < 8:
        print(f"ERROR: only {n_weeks} complete weeks"); sys.exit(1)
    X = np.array([r[:n_weeks * week] for r in rows])
    z0 = (X <= 0).mean(1)
    print(f"zero share per series before outage handling: median {np.median(z0):.3f}, 10% {np.quantile(z0, .1):.3f}, 90% {np.quantile(z0, .9):.3f}")
    # measurement outages: slots in which more than half of all series are zero are treated as missing
    # in every series and filled by linear interpolation (rule fixed for all confirmation datasets;
    # it changes nothing in CESNET, where no such slots exist)
    outage = (X <= 0).mean(0) > 0.5
    print(f"outage slots (>50 % of series zero): {outage.sum()} of {X.shape[1]} ({outage.mean():.2%})")
    if outage.any() and (~outage).sum() > 2:
        t = np.arange(X.shape[1])
        for i in range(len(X)):
            X[i, outage] = np.interp(t[outage], t[~outage], X[i, ~outage])
    # measurement glitches: single slots above 100 x the series median are counter artefacts (in GEANT
    # they reach 1e3-1e6 x the median and a single slot carries up to 40 % of the total volume);
    # they are interpolated. The threshold leaves CESNET untouched (its max/median ratio is <= 94).
    t = np.arange(X.shape[1])
    n_glitch = 0
    for i in range(len(X)):
        med = np.median(X[i][X[i] > 0]) if (X[i] > 0).any() else 0.0
        bad = X[i] > 100 * med if med > 0 else np.zeros(X.shape[1], bool)
        if bad.any() and (~bad).sum() > 2:
            X[i, bad] = np.interp(t[bad], t[~bad], X[i, ~bad])
            n_glitch += int(bad.sum())
    print(f"glitch slots (> 100 x median) interpolated: {n_glitch} in {len(X)} series")
    zero = (X <= 0).mean(1)
    print(f"zero share after: median {np.median(zero):.3f}, 10% {np.quantile(zero, .1):.3f}, 90% {np.quantile(zero, .9):.3f}")
    keep = np.where(zero <= a.max_zero_frac)[0]
    print(f"{len(X)} series, {T} slots -> {n_weeks} complete weeks; {len(keep)} series with <= {a.max_zero_frac:.0%} zeros")
    keep = keep[np.argsort(-X[keep].mean(1))]
    if len(keep) < 10:
        print(f"ERROR: only {len(keep)} eligible series; nothing written"); sys.exit(1)
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(f"data/{a.dataset}_pool.npz", X=X[keep], names=np.array([names[i] for i in keep]),
                        slots_per_day=sp["spd"], n_weeks=n_weeks, feature=feat)
    print(f"written data/{a.dataset}_pool.npz with all {len(keep)} eligible series (null pool of 12_real_test.py)")
    keep = keep[:a.n]
    X, names = X[keep], [names[i] for i in keep]
    path = f"data/{a.dataset}.npz"
    np.savez_compressed(path, X=X, names=np.array(names), slots_per_day=sp["spd"], n_weeks=n_weeks, feature=feat)
    q = n_weeks // 4
    print(f"written {path}: {X.shape}, {sp['spd']} slots/day, {n_weeks} weeks "
          f"(train weeks 1-{2 * q}, reference {2 * q + 1}-{3 * q}, control {3 * q + 1}-{4 * q})")
    for nm, x in zip(names, X):
        print(f"  {nm:>8}: mean {x.mean():.3e}, zeros {(x <= 0).mean():.3%}")


if __name__ == "__main__":
    main()
