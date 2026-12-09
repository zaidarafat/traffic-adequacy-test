"""Step 5 (Paper 1, gap 1): compare the integral score Q with evaluation metrics used in the
literature - discriminative and predictive scores (TimeGAN), Context-FID (PSA-GAN), k-NN
precision/recall and authenticity - on exactly the same synthetic and real series.

    python 05_published_metrics.py --data data/cesnet_institutions.npz
    python 05_published_metrics.py --data data/demo.npz --mode quick

Needs results/<tag>/tables/all_rows.csv from 03_evaluate.py. Writes
results/<tag>/tables/P_*.csv and results/<tag>/summary_published.txt.
Analysis decided before running (7 Nov 2026):
  P1  AUC for downstream adequacy and Spearman with the queueing error D, every metric;
  P2  calibrated acceptance: each metric gets the same treatment as Q - a series is accepted if
      its value is within the 95 % range of the real replica windows of that source series;
      acceptance rates per generator; known-truth check on REAL-ctrl (should be accepted) and
      on IID / SEAS-IID (no memory; should be rejected);
  P3  cluster bootstrap over source series (2000 resamples) of the AUC difference Q - metric.
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.dataset_env import set_from_argv
set_from_argv()
from trafficfid.config import ALL_GENERATORS
from trafficfid.data import load, split, replica_windows
from trafficfid import published_metrics as pm


class Tee:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")
        self.o = sys.stdout

    def write(self, s):
        self.o.write(s); self.f.write(s); self.f.flush()

    def flush(self):
        self.o.flush(); self.f.flush()


def auc(score, positive):
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    tag = os.path.splitext(os.path.basename(a.data))[0] + ("_quick" if a.mode == "quick" else "")
    root = os.path.join("results", tag)
    sys.stdout = Tee(os.path.join("logs", f"05_published_{tag}.log"))
    import torch
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    cfg = pm.SETTINGS[a.mode]
    print(f"=== {time.ctime()}  {a.data}  mode {a.mode}  device {dev}  settings {cfg}")

    X, names = load(a.data)
    gens = {g: np.load(os.path.join(root, "synthetic", f"{g}.npz"))["Y"]
            for g in ALL_GENERATORS if os.path.exists(os.path.join(root, "synthetic", f"{g}.npz"))}
    base = pd.read_csv(os.path.join(root, "tables", "all_rows.csv"))
    out_rows = os.path.join(root, "tables", "P_published_rows.csv")
    done = pd.read_csv(out_rows) if os.path.exists(out_rows) else pd.DataFrame()
    t0 = time.time()
    rows = done.to_dict("records")
    for s, x in enumerate(X):
        if len(done) and (done.series == s).any():
            print(f"  series {s + 1}: exists, skipped"); continue
        p = split(x)
        ref = p["ref"]
        lmu, lsd = np.log1p(ref).mean(), np.log1p(ref).std() + 1e-12

        def z(v):
            v = np.clip(np.nan_to_num(np.asarray(v, float), nan=0, posinf=100 * ref.max()), 0, 100 * ref.max())
            return (np.log1p(v) - lmu) / lsd

        rng = np.random.default_rng([7, s])
        zr, ztr = z(ref), z(p["train"])
        enc = pm.train_encoder(ztr, cfg["enc_steps"], dev, seed=s)
        w_ref = pm.windows(zr, cfg["n_win"], rng)
        w_tr = pm.windows(ztr, cfg["n_win"], rng)
        e_ref, e_tr = pm.embed(enc, w_ref, dev), pm.embed(enc, w_tr, dev)
        cands = [("REAL-replica", i, w) for i, w in enumerate(replica_windows(p["train"]))]
        cands.append(("REAL-ctrl", 0, p["ctrl"]))
        for g, Y in gens.items():
            cands += [(g, r, Y[s, r]) for r in range(Y.shape[1])]
        for k, (g, r, y) in enumerate(cands):
            w = pm.windows(z(y), cfg["n_win"], rng)
            e = pm.embed(enc, w, dev)
            prec, rec = pm.precision_recall(e_ref, e)
            rows.append({"series": s, "generator": g, "rep": r,
                         "discriminative": pm.discriminative(w_ref, w, cfg["clf_steps"], dev, seed=k),
                         "predictive": pm.predictive(w_ref, w, cfg["clf_steps"], dev, seed=k),
                         "context_fid": pm.frechet(e_ref, e), "precision": prec, "recall": rec,
                         "authenticity": pm.authenticity(e_tr, e)})
        pd.DataFrame(rows).to_csv(out_rows, index=False)
        print(f"  series {s + 1}/{len(X)} ({names[s]}): {len(cands)} candidates, {(time.time() - t0) / 60:.1f} min")

    P = pd.DataFrame(rows)
    df = base.merge(P, on=["series", "generator", "rep"], how="inner")
    # oriented scores: higher = better for every metric
    for m in pm.METRICS:
        df[f"s_{m}"] = df[m] if pm.HIGHER_IS_BETTER[m] else -df[m]
    ours = ["Q_geo", "Q_marg", "q_ACF_err", "q_MMD_win"]
    allm = ours + [f"s_{m}" for m in pm.METRICS if m != "authenticity"]

    # ---- P2 calibrated acceptance (95 % range of the real replica windows of the same series)
    for m in allm:
        if m in ours:
            df[f"acc_{m}"] = df[m] >= 0.5
            continue
        lo = df[df.generator == "REAL-replica"].groupby("series")[m].quantile(0.05)
        df[f"acc_{m}"] = df[m] >= df["series"].map(lo)
    df.to_csv(os.path.join(root, "tables", "P_merged_rows.csv"), index=False)
    cand = df[df.generator != "REAL-replica"]
    order = [g for g in ALL_GENERATORS if g in set(cand.generator)]
    accept = cand.groupby("generator")[[f"acc_{m}" for m in allm]].mean().loc[order]
    accept.columns = allm
    accept.to_csv(os.path.join(root, "tables", "P2_acceptance_by_generator.csv"))
    truth = cand[cand.generator.isin(["REAL-ctrl", "IID", "SEAS-IID"])]
    kt = []
    for m in allm:
        pos = truth.generator == "REAL-ctrl"
        acc = truth[f"acc_{m}"]
        kt.append({"metric": m, "accept_REAL-ctrl": acc[pos].mean(), "reject_IID": 1 - acc[truth.generator == "IID"].mean(),
                   "reject_SEAS-IID": 1 - acc[truth.generator == "SEAS-IID"].mean(),
                   "known_truth_bal_acc": 0.5 * (acc[pos].mean() + 1 - acc[~pos].mean())})
    kt = pd.DataFrame(kt)
    kt.to_csv(os.path.join(root, "tables", "P2_known_truth.csv"), index=False)

    # ---- P1 association with the queueing error, P3 bootstrap of AUC differences
    G = cand[cand.generator != "REAL-ctrl"]

    def assoc(G):
        y = G["adequate"].to_numpy(bool)
        return {m: (auc(G[m].to_numpy(), y), stats.spearmanr(G[m], -G["D"]).statistic) for m in allm}
    pt = assoc(G)
    rng = np.random.default_rng(0)
    ser = G.series.unique()
    boot = {m: [] for m in allm}
    for _ in range(2000):
        Gb = pd.concat([G[G.series == s] for s in rng.choice(ser, len(ser))])
        t = assoc(Gb)
        for m in allm:
            boot[m].append(t["Q_geo"][0] - t[m][0])
    rec = []
    for m in allm:
        d = np.array(boot[m])
        rec.append({"metric": m, "AUC_adequate": pt[m][0], "spearman_vs_D": pt[m][1],
                    "AUC_Q_minus_metric": pt["Q_geo"][0] - pt[m][0],
                    "diff_95CI": f"[{np.quantile(d, .025):.3f}, {np.quantile(d, .975):.3f}]"})
    p1 = pd.DataFrame(rec)
    p1.to_csv(os.path.join(root, "tables", "P1_association_and_bootstrap.csv"), index=False)

    with open(os.path.join(root, "summary_published.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 220)
        f.write("P1/P3. Prediction of downstream adequacy (utilisation-matched queue)\n" + p1.round(3).to_string(index=False) + "\n\n")
        f.write("P2. Acceptance rate by generator (calibrated on real replica windows)\n" + accept.round(2).to_string() + "\n\n")
        f.write("P2. Known-truth check\n" + kt.round(3).to_string(index=False) + "\n\n")
        f.write("Authenticity (share of synthetic windows not copied from training data), mean by generator\n"
                + cand.groupby("generator")["authenticity"].mean().loc[order].round(3).to_string() + "\n")
    print(open(os.path.join(root, "summary_published.txt"), encoding="utf-8").read())
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
