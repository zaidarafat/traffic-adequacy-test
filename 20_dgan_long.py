"""Major revision of Paper 1 (supervisor's review, 9 Dec 2026): DoppelGANger with the settings of the
original paper and long-sequence generation (DGAN-long).

Pre-specified 9 Dec 2026, before any run:
  * implementation: gretel-synthetics DGAN (PyTorch port of DoppelGANger, as for DGAN);
  * settings of the original paper (Lin et al., IMC 2020): batch size 100, 400 epochs, Adam with
    learning rate 1e-3 and beta1 0.5 for generator and both discriminators, gradient penalty 10,
    one-layer LSTM feature generator with 100 units, MLP attribute generator (100 units),
    five-layer MLP discriminator with 200 units (the fixed architecture of the implementation), auxiliary attribute discriminator, and the
    auto-normalisation of every example (per-example min/max generated as attributes);
  * long sequences: one training example is a whole evaluation-length window (EVAL_WEEKS weeks,
    the length of every evaluated series) cut from the training weeks with a stride of one week, so
    the generator produces the complete evaluated horizon as ONE sequence (no independent weeks);
    the generator emits one day per LSTM step (sample_len = slots per day; 70 steps for 10 weeks);
  * attribute = series index (discrete), as in DGAN; features = log1p of the traffic;
  * three sequences per test source; if the attribute generator never produces a source after
    200 generation rounds, its sequences are taken from other sources and this is logged;
  * evaluated afterwards by 12_real_test.py and 17_real_baselines.py without any change.

    python 20_dgan_long.py --data data/cesnet_institutions.npz
"""
import argparse
import os
import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
from trafficfid.config import WEEK, EVAL_WEEKS, REPLICATES, SLOTS_PER_DAY
from trafficfid.data import load, split

import importlib.util
_spec = importlib.util.spec_from_file_location("bench", os.path.join(os.path.dirname(os.path.abspath(__file__)), "06_defect_benchmark.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    import torch
    from gretel_synthetics.timeseries_dgan.dgan import DGAN
    from gretel_synthetics.timeseries_dgan.config import DGANConfig, OutputType
    tag = os.path.splitext(os.path.basename(a.data))[0]
    out = os.path.join("results", tag, "synthetic")
    os.makedirs(out, exist_ok=True)
    sys.stdout = bench.Tee(os.path.join("logs", f"20_dgan_long_{tag}.log"))
    path = os.path.join(out, "DGAN-long.npz")
    if os.path.exists(path) and not a.force:
        print(f"{path} exists, skipped"); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    X, names = load(a.data)
    n = EVAL_WEEKS * WEEK
    F, S = [], []
    for s, x in enumerate(X):
        tr = np.log1p(np.maximum(split(x)["train"], 0))
        kw = len(tr) // WEEK
        for w in range(0, kw - EVAL_WEEKS + 1):
            F.append(tr[w * WEEK:w * WEEK + n]); S.append(s)
    F, S = np.array(F, dtype=np.float32), np.array(S)
    cfg = DGANConfig(max_sequence_len=n, sample_len=SLOTS_PER_DAY, batch_size=min(100, len(F)), epochs=a.epochs,
                     generator_learning_rate=1e-3, discriminator_learning_rate=1e-3,
                     attribute_discriminator_learning_rate=1e-3, generator_beta1=0.5, discriminator_beta1=0.5,
                     attribute_discriminator_beta1=0.5, feature_num_layers=1, feature_num_units=100,
                     attribute_num_units=100,
                     gradient_penalty_coef=10.0, apply_example_scaling=True, use_attribute_discriminator=True,
                     cuda=(dev == "cuda"))
    print(f"=== {time.ctime()}  {a.data}  device {dev}")
    print(f"DGAN-long: {len(F)} training sequences of {n} slots ({EVAL_WEEKS} weeks), sample_len {SLOTS_PER_DAY} "
          f"({n // SLOTS_PER_DAY} LSTM steps), batch {cfg.batch_size}, {a.epochs} epochs")
    t0 = time.time()
    model = DGAN(cfg)
    model.train_numpy(features=F[:, :, None], feature_types=[OutputType.CONTINUOUS],
                      attributes=S[:, None].astype(np.float32), attribute_types=[OutputType.DISCRETE])
    print(f"DGAN-long: trained in {(time.time() - t0) / 60:.1f} min")
    n_ser = len(X)
    pools = {s: [] for s in range(n_ser)}
    for it in range(200):
        if all(len(v) >= REPLICATES for v in pools.values()):
            break
        at, f = model.generate_numpy(max(cfg.batch_size, 4 * n_ser))
        f = np.asarray(f, dtype=float).reshape(len(at), n)
        for s_, seq in zip(np.asarray(at).reshape(len(at), -1)[:, 0], f):
            s_ = int(round(float(s_)))
            if 0 <= s_ < n_ser and len(pools[s_]) < REPLICATES:
                pools[s_].append(seq)
    short = {s: REPLICATES - len(v) for s, v in pools.items() if len(v) < REPLICATES}
    if short:
        print(f"DGAN-long: attribute never generated for some series, sequences taken from other series: {short}")
    allseq = [q for v in pools.values() for q in v]
    rng = np.random.default_rng(a.seed)
    Y = np.zeros((n_ser, REPLICATES, n), dtype=np.float32)
    for s in range(n_ser):
        seqs = pools[s] + [allseq[i] for i in rng.integers(0, len(allseq), REPLICATES - len(pools[s]))]
        Y[s] = np.expm1(np.clip(np.array(seqs[:REPLICATES]), 0, 60))
    lr = np.log1p(np.stack([split(x)["ref"] for x in X]))
    lz = np.log1p(Y.astype(float))
    print(f"DGAN-long: sanity log1p mean/sd synthetic {lz.mean():.2f}/{lz.std():.2f}  reference {lr.mean():.2f}/{lr.std():.2f}")
    np.savez_compressed(path, Y=Y, missing=np.array([short.get(s, 0) for s in range(n_ser)]))
    print(f"=== finished {time.ctime()}, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
