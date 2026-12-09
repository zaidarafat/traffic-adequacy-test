"""Pre-specified follow-up analyses (decided before computing, 7 Nov 2026):
F1  natural variability of the queueing error: D between disjoint real 10-week windows of the same series;
F2  sensitivity: integral score without the tail-index criterion (Q_geo without alpha);
F3  cluster bootstrap over source series (2000 resamples) of AUC and balanced accuracy at 0.5."""
import sys, os, itertools, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trafficfid.config import WEEK
from trafficfid.data import load
from trafficfid import series_criteria as sc

data, rows, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
X, names = load(data)
# ---------------- F1
rec = []
for s, x in enumerate(X):
    win = [x[k * 10 * WEEK:(k + 1) * 10 * WEEK] for k in range(4)]
    for i, j in itertools.permutations(range(4), 2):      # j = reference, i = candidate
        ref = win[j]
        for mode in ("own", "ref"):
            d = sc.downstream_error(sc.downstream(win[i], ref, mode), sc.downstream(ref, ref, mode), ref.mean())
            rec.append({"series": s, "cand_block": i + 1, "ref_block": j + 1, "mode": mode, "D": d})
f1 = pd.DataFrame(rec)
f1.to_csv(f"{out}/F1_real_vs_real_D.csv", index=False)
df = pd.read_csv(rows)
g = df[df.generator != "REAL-replica"]
summ = pd.concat([
    f1[f1["mode"] == "own"].groupby(lambda i: "REAL disjoint windows")["D"].describe(percentiles=[.5, .9]),
    g.groupby("generator")["D"].describe(percentiles=[.5, .9])])
print("F1. Utilisation-matched queueing error D: real-vs-real vs generators\n", summ[["mean", "50%", "90%"]].round(2))
# ---------------- F2
qn = [c for c in sc.CRITERIA if c != "alpha_err"]
df["Q_geo_noalpha"] = np.exp(np.log(df[[f"q_{c}" for c in qn]].clip(lower=1e-12)).mean(1))
df.to_csv(f"{out}/all_rows_with_noalpha.csv", index=False)
G = df[~df.generator.isin(["REAL-replica", "REAL-ctrl"])].copy()

def auc(sc_, y):
    pos, neg = sc_[y], sc_[~y]
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

def bacc(sc_, y, th=0.5):
    d = sc_ >= th
    return 0.5 * ((d & y).sum() / max(y.sum(), 1) + (~d & ~y).sum() / max((~y).sum(), 1))

metrics = ["Q_geo", "Q_geo_noalpha", "Q_arith", "Q_marg", "q_ACF_err", "q_MMD_win"]
def table(G):
    y = G["adequate"].to_numpy()
    return {m: (auc(G[m].to_numpy(), y), bacc(G[m].to_numpy(), y), stats.spearmanr(-G[m], G["D"]).statistic) for m in metrics}
point = table(G)
# ---------------- F3
rng = np.random.default_rng(0)
series = G.series.unique()
boots = {m: [] for m in metrics}
diff = []
for b in range(2000):
    pick = rng.choice(series, len(series), replace=True)
    Gb = pd.concat([G[G.series == s] for s in pick])
    t = table(Gb)
    for m in metrics:
        boots[m].append(t[m])
    diff.append(t["Q_geo"][1] - t["Q_marg"][1])
res = []
for m in metrics:
    a = np.array(boots[m])
    res.append({"score": m, "AUC": point[m][0], "AUC_95CI": f"[{np.quantile(a[:,0],.025):.3f}, {np.quantile(a[:,0],.975):.3f}]",
                "BalAcc@0.5": point[m][1], "BalAcc_95CI": f"[{np.quantile(a[:,1],.025):.3f}, {np.quantile(a[:,1],.975):.3f}]",
                "Spearman": point[m][2]})
res = pd.DataFrame(res)
res.to_csv(f"{out}/F2F3_scores_with_CI.csv", index=False)
print("\nF2/F3. Prediction of downstream adequacy (utilisation-matched queue), cluster bootstrap over 20 series\n", res.round(3).to_string(index=False))
d = np.array(diff)
print(f"\nBalanced accuracy difference Q_geo - Q_marg: {point['Q_geo'][1]-point['Q_marg'][1]:.3f}, 95% CI [{np.quantile(d,.025):.3f}, {np.quantile(d,.975):.3f}], P(diff<=0) = {(d<=0).mean():.4f}")
print("\nAcceptance at 0.5 by generator (share of series x replicates):")
acc = df[df.generator != "REAL-replica"].groupby("generator")[["Q_marg", "Q_geo", "Q_geo_noalpha"]].apply(lambda t: (t >= 0.5).mean())
print(acc.round(2))
