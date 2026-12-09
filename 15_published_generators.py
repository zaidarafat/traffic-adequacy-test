"""Published generators in their original implementations: DoppelGANger (gretel-synthetics DGAN) and
Diffusion-TS (official code). Output in the same format as 02_generate.py:
results/<tag>/synthetic/DGAN.npz and results/<tag>/synthetic/Diffusion-TS.npz.

    pip install gretel-synthetics --no-deps
    pip install category_encoders einops
    python 15_published_generators.py --data data/cesnet_institutions.npz --mode full
    python 15_published_generators.py --data data/demo.npz --mode quick        # pipeline test

Added 10 Nov 2026, after the confirmation runs; criteria, thresholds and the evaluation code are
unchanged, the new generators are evaluated with `12_real_test.py --data ...` (only the missing
generators are evaluated, earlier rows are kept).
"""
import argparse
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
from trafficfid.config import WEEK, EVAL_WEEKS, REPLICATES, PUBLISHED_GEN
from trafficfid.data import load, split
from trafficfid import published_generators as pg


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--only", nargs="*", default=None, choices=PUBLISHED_GEN)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import torch
    tag = os.path.splitext(os.path.basename(a.data))[0] + ("_quick" if a.mode == "quick" else "")
    out = os.path.join("results", tag, "synthetic")
    os.makedirs(out, exist_ok=True)
    sys.stdout = Tee(os.path.join("logs", f"15_published_generators_{tag}.log"))
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    X, names = load(a.data)
    parts = [split(x) for x in X]
    trains = [p["train"] for p in parts]
    lr = np.log1p(np.stack([p["ref"] for p in parts]))
    print(f"=== {time.ctime()}  {a.data}  {len(X)} series  mode {a.mode}  device {dev}")
    for g in (a.only or PUBLISHED_GEN):
        path = os.path.join(out, f"{g}.npz")
        if os.path.exists(path) and not a.force:
            print(f"{g}: exists, skipped"); continue
        t0 = time.time()
        fn = pg.run_dgan if g == "DGAN" else pg.run_diffusion_ts
        Y, model = fn(trains, EVAL_WEEKS, REPLICATES, a.mode, dev, a.seed)
        lz = np.log1p(Y.astype(float))
        print(f"{g}: sanity log1p mean/sd synthetic {lz.mean():.2f}/{lz.std():.2f}  "
              f"reference {lr.mean():.2f}/{lr.std():.2f}  finite {np.isfinite(Y).mean():.3f}")
        np.savez_compressed(path, Y=Y.astype(np.float32))
        print(f"{g}: done in {(time.time() - t0) / 60:.1f} min")
    print(f"=== finished {time.ctime()}")


if __name__ == "__main__":
    main()
