"""Step 3: evaluate every synthetic series against the held-out reference weeks 21-30, compute the
criteria, the integral score Q and the queueing (downstream) error, and test which score predicts
the downstream error.

    python 03_evaluate.py --data data/cesnet_institutions.npz
    python 03_evaluate.py --data data/demo.npz --mode quick

Writes results/<tag>/tables/*.csv, results/<tag>/figs/*.png and results/<tag>/summary.txt.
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
from trafficfid.config import WEEK, ALL_GENERATORS, CLASSICAL, NEURAL, TOL_QUANTILE
from trafficfid.data import load, split, replica_windows
from trafficfid import series_criteria as sc

SCORES = ["Q_geo", "Q_arith", "Q_min", "Q_marg"] + [f"q_{c}" for c in sc.CRITERIA]


def auc(score, positive):
    """ROC AUC of `score` (higher = predicted adequate) for the binary label `positive`."""
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate_series(s, x, gens, rng_seed=0):
    p = split(x)
    ref = p["ref"]
    rng = np.random.default_rng([rng_seed, s])
    rs = sc.reference_stats(ref, rng=rng)
    scale = ref.mean()
    dref = {k: sc.downstream(ref, ref, k) for k in ("own", "ref")}

    def D_of(y):
        return {k: sc.downstream_error(sc.downstream(y, ref, k), dref[k], scale) for k in ("own", "ref")}

    reps = replica_windows(p["train"])
    rep_err = [sc.errors(w, ref, rs, rng=rng) for w in reps]
    tol = sc.tolerances(rep_err, TOL_QUANTILE)
    rep_D = [D_of(w) for w in reps]
    u_D = float(np.quantile([d["own"] for d in rep_D], TOL_QUANTILE))
    u_Dref = float(np.quantile([d["ref"] for d in rep_D], TOL_QUANTILE))
    rows = []

    def add(gen, r, y):
        # diverged generators can emit inf/NaN: cap at 100 x the reference maximum
        y = np.nan_to_num(np.asarray(y, float), nan=0.0, posinf=100 * ref.max(), neginf=0.0)
        y = np.clip(y, 0, 100 * ref.max())
        e = sc.errors(y, ref, rs, rng=rng)
        q = sc.scores(e, tol)
        d = D_of(y)
        row = {"series": s, "generator": gen, "rep": r, "D": d["own"], "u_D": u_D, "D_ref": d["ref"], "u_Dref": u_Dref}
        row.update({f"e_{c}": e[c] for c in sc.CRITERIA})
        row.update({f"q_{c}": q[c] for c in sc.CRITERIA})
        row["Q_geo"] = sc.aggregate(q, sc.CRITERIA, "geometric")
        row["Q_arith"] = sc.aggregate(q, sc.CRITERIA, "arithmetic")
        row["Q_min"] = sc.aggregate(q, sc.CRITERIA, "minimum")
        row["Q_marg"] = sc.aggregate(q, sc.MARGINAL, "geometric")
        rows.append(row)

    for i, w in enumerate(reps):
        add("REAL-replica", i, w)
    add("REAL-ctrl", 0, p["ctrl"])
    for g, Y in gens.items():
        for r in range(Y.shape[1]):
            add(g, r, Y[s, r].astype(float))
    tolrow = {"series": s, **{f"u_{c}": tol[c] for c in sc.CRITERIA}, "u_D": u_D, "u_Dref": u_Dref,
              "H_ref": rs["H"], "alpha_ref": rs["alpha"]}
    return rows, tolrow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", choices=["quick", "full"], default="full")
    a = ap.parse_args()
    tag = os.path.splitext(os.path.basename(a.data))[0] + ("_quick" if a.mode == "quick" else "")
    root = os.path.join("results", tag)
    for d in ("tables", "figs"):
        os.makedirs(os.path.join(root, d), exist_ok=True)

    X, names = load(a.data)
    gens = {}
    for g in ALL_GENERATORS:
        f = os.path.join(root, "synthetic", f"{g}.npz")
        if os.path.exists(f):
            gens[g] = np.load(f)["Y"]
    missing = [g for g in CLASSICAL + NEURAL if g not in gens]
    print(f"series {len(X)}; generators found: {list(gens)}" + (f"; MISSING: {missing}" if missing else ""))

    t0 = time.time()
    rows, tols = [], []
    for s, x in enumerate(X):
        r, t = evaluate_series(s, x, gens)
        rows += r
        tols.append(t)
        print(f"  series {s + 1}/{len(X)} ({names[s]}) done, {time.time() - t0:.0f} s")
    df = pd.DataFrame(rows)
    df["series_name"] = [names[s] for s in df["series"]]
    df["adequate"] = df["D"] <= df["u_D"]
    df["adequate_ref"] = df["D_ref"] <= df["u_Dref"]
    df.to_csv(os.path.join(root, "tables", "all_rows.csv"), index=False)
    pd.DataFrame(tols).to_csv(os.path.join(root, "tables", "tolerances.csv"), index=False)

    cand = df[df.generator != "REAL-replica"].copy()
    order = [g for g in ["REAL-ctrl"] + CLASSICAL + NEURAL if g in set(cand.generator)]

    # ---- Table A: mean scores per generator
    cols = [f"q_{c}" for c in sc.CRITERIA] + ["Q_marg", "Q_arith", "Q_geo", "D", "adequate", "D_ref", "adequate_ref"]
    tabA = cand.groupby("generator")[cols].mean().loc[order]
    tabA_sd = cand.groupby("generator")[["Q_marg", "Q_geo", "D"]].std().loc[order]
    tabA.to_csv(os.path.join(root, "tables", "A_scores_by_generator.csv"))
    tabA_sd.to_csv(os.path.join(root, "tables", "A_scores_by_generator_sd.csv"))

    # ---- Table B: association with the downstream error (B: utilisation-matched queue; B2: same-capacity queue)
    gen_rows = cand[cand.generator != "REAL-ctrl"]

    def assoc(Dcol, Acol):
        recs = []
        for m in SCORES:
            rho = stats.spearmanr(-gen_rows[m], gen_rows[Dcol]).statistic
            taus = []
            for s_, g in gen_rows.groupby("series"):
                gm = g.groupby("generator")[[m, Dcol]].mean()
                if gm[m].nunique() > 1:
                    taus.append(stats.kendalltau(-gm[m], gm[Dcol]).statistic)
            recs.append({"score": m, "spearman_vs_D": rho,
                         "kendall_rank_per_series": np.nanmean(taus) if taus else np.nan,
                         "AUC_adequate": auc(gen_rows[m].to_numpy(), gen_rows[Acol].to_numpy())})
        return pd.DataFrame(recs)

    tabB = assoc("D", "adequate")
    tabB2 = assoc("D_ref", "adequate_ref")
    tabB.to_csv(os.path.join(root, "tables", "B_prediction_of_downstream_error.csv"), index=False)
    tabB2.to_csv(os.path.join(root, "tables", "B2_prediction_same_capacity_queue.csv"), index=False)

    # ---- Table C: decisions at threshold 0.5
    recs = []
    for m in ["Q_geo", "Q_arith", "Q_marg"]:
        dec = gen_rows[m] >= 0.5
        y = gen_rows["adequate"]
        tp, tn = (dec & y).sum(), (~dec & ~y).sum()
        fp, fn = (dec & ~y).sum(), (~dec & y).sum()
        tpr = tp / max(tp + fn, 1); tnr = tn / max(tn + fp, 1)
        recs.append({"score": m, "accepted": int(dec.sum()), "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                     "balanced_accuracy": 0.5 * (tpr + tnr)})
    tabC = pd.DataFrame(recs)
    tabC.to_csv(os.path.join(root, "tables", "C_decisions_at_0.5.csv"), index=False)

    with open(os.path.join(root, "summary.txt"), "w", encoding="utf-8") as f:
        pd.set_option("display.width", 200)
        f.write(f"data {a.data}, series {len(X)}, generators {order}\n\n")
        f.write("A. Mean scores by generator\n" + tabA.round(3).to_string() + "\n\n")
        f.write("A_sd\n" + tabA_sd.round(3).to_string() + "\n\n")
        f.write("B. Association with the downstream error, utilisation-matched queue (capacity = own mean / rho)\n" + tabB.round(3).to_string(index=False) + "\n\n")
        f.write("B2. Same, queue with capacity = reference mean / rho (level-sensitive)\n" + tabB2.round(3).to_string(index=False) + "\n\n")
        f.write("C. Accept/reject decisions at threshold 0.5\n" + tabC.round(3).to_string(index=False) + "\n")
    print(open(os.path.join(root, "summary.txt"), encoding="utf-8").read())

    make_figures(df, X, gens, root, order)
    print(f"finished in {(time.time() - t0) / 60:.1f} min; results in {root}")


def make_figures(df, X, gens, root, order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cand = df[(df.generator != "REAL-replica")]
    cmap = plt.get_cmap("tab10")
    col = {g: cmap(i % 10) for i, g in enumerate(order)}

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, m, lab in zip(axs, ["Q_marg", "Q_geo"], ["Marginal score $Q_{marg}$", "Integral score $Q$"]):
        for g in order:
            d = cand[cand.generator == g]
            ax.scatter(d[m], d["D"], s=14, alpha=0.7, color=col[g], label=g)
        ax.set_xlabel(lab); ax.set_xlim(-0.02, 1.02); ax.grid(alpha=0.3)
    axs[0].set_ylabel("Queueing error $D$ (mean |log ratio|)")
    axs[0].set_yscale("symlog", linthresh=0.05)
    axs[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(root, "figs", "fig_scores_vs_queue_error.png"), dpi=200)
    plt.close(fig)

    s = 0
    x = split(X[s])["ref"]
    show = [g for g in order if g != "REAL-ctrl"]
    fig, axs = plt.subplots(len(show) + 1, 1, figsize=(10, 1.25 * (len(show) + 1)), sharex=True)
    t = np.arange(WEEK) / 144
    axs[0].plot(t, x[:WEEK], lw=0.6, color="k"); axs[0].set_ylabel("real", rotation=0, ha="right", fontsize=8)
    for ax, g in zip(axs[1:], show):
        ax.plot(t, gens[g][s, 0, :WEEK], lw=0.6, color=col[g]); ax.set_ylabel(g, rotation=0, ha="right", fontsize=8)
    for ax in axs:
        ax.set_yticks([])
    axs[-1].set_xlabel("days")
    fig.tight_layout(); fig.savefig(os.path.join(root, "figs", "fig_example_week.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(sc.ACF_LAGS, sc.acf(x), "k-", lw=2, label="real (reference)")
    for g in show:
        ax.semilogx(sc.ACF_LAGS, sc.acf(gens[g][s, 0]), lw=1, color=col[g], label=g)
    ax.set_xlabel("lag (10-minute slots)"); ax.set_ylabel("ACF"); ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(root, "figs", "fig_acf.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
