"""Step 1: download CESNET-TimeSeries24 (institutions, 10-minute aggregation) with the official
cesnet-tszoo package and export the n_bytes series of the selected institutions to data/cesnet_institutions.npz.

    python 01_get_data.py                  # real data (downloads about 1-1.5 GB the first time)
    python 01_get_data.py --demo           # synthetic stand-in, for testing the pipeline only

Selection: series with at most 1 % zero (missing) slots over the 40 weeks, the --n with the
largest mean volume. Everything is logged to logs/01_get_data.log.
"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.config import WEEK, N_WEEKS, SLOTS_PER_DAY
from trafficfid.data import demo_dataset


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
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--n", type=int, default=20, help="number of institutions to keep")
    ap.add_argument("--data_root", default="tszoo_data")
    ap.add_argument("--max_zero_frac", type=float, default=0.01)
    ap.add_argument("--out", default="data/cesnet_institutions.npz",
                    help="use --n 1000 --out data/cesnet_institutions_pool.npz for the null pool of 12_real_test.py")
    a = ap.parse_args()
    sys.stdout = Tee("logs/01_get_data.log")
    os.makedirs("data", exist_ok=True)

    if a.demo:
        X, names = demo_dataset(n_series=6)
        np.savez_compressed("data/demo.npz", X=X, names=np.array(names))
        print(f"demo dataset written: data/demo.npz  shape {X.shape}")
        return

    from cesnet_tszoo.datasets import CESNET_TimeSeries24
    from cesnet_tszoo.configs import TimeBasedConfig

    print("Opening / downloading CESNET-TimeSeries24 (institutions, 10_minutes) ...")
    ds = CESNET_TimeSeries24.get_dataset(a.data_root, source_type="institutions",
                                         aggregation="10_minutes", dataset_type="time_based",
                                         display_details=True)
    cfg = TimeBasedConfig(ts_ids=1.0, train_time_period=1.0, features_to_take=["n_bytes"],
                          default_values=0, include_time=True, include_ts_id=True,
                          train_workers=0, val_workers=0, test_workers=0, all_workers=0,
                          init_workers=0, nan_threshold=1.0, random_state=0)
    ds.set_dataset_config_and_initialize(cfg, workers=0)
    df = ds.get_train_df(workers=0)
    print("columns:", list(df.columns), " rows:", len(df))

    id_col = "id_institution" if "id_institution" in df.columns else \
        [c for c in df.columns if "id" in c.lower() and "time" not in c.lower()][0]
    time_col = "id_time" if "id_time" in df.columns else [c for c in df.columns if "time" in c.lower()][0]
    n_need = N_WEEKS * WEEK
    rows, names = [], []
    n_padded = 0
    for sid, g in df.groupby(id_col):
        g = g.sort_values(time_col)
        x = np.nan_to_num(g["n_bytes"].to_numpy(float), nan=0.0)
        short = n_need - len(x)
        if short > SLOTS_PER_DAY:          # more than one day missing at the end: drop the series
            continue
        if short > 0:
            # the 10-minute release has 40 298 slots (22 fewer than 40 full weeks); the missing
            # slots at the very end (control weeks only) are filled with the same slots one week earlier
            x = np.concatenate([x, x[len(x) - WEEK:len(x) - WEEK + short]])
            n_padded = short
        x = x[:n_need]
        rows.append(x)
        names.append(str(sid))
    if not rows:
        print("ERROR: no series with 40 weeks of data; send logs/01_get_data.log"); return
    print(f"slots per series in the release: {n_need - n_padded}; padded at the end: {n_padded}")
    X = np.array(rows)
    zero = (X <= 0).mean(1)
    keep = np.where(zero <= a.max_zero_frac)[0]
    print(f"{len(X)} series with >= 40 weeks; {len(keep)} with <= {a.max_zero_frac:.0%} zero slots")
    keep = keep[np.argsort(-X[keep].mean(1))][:a.n]
    X, names = X[keep], [names[i] for i in keep]
    np.savez_compressed(a.out, X=X, names=np.array(names))
    print(f"written {a.out}  shape {X.shape}")
    for nm, x in zip(names, X):
        print(f"  id {nm:>6}: mean {x.mean():.3e} B/10min, zero slots {(x <= 0).mean():.3%}")


if __name__ == "__main__":
    main()
