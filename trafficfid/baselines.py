"""Additional baselines, estimator variants and queueing (QoS) statistics for the major revision of
Paper 1 (pre-specified 9 Dec 2026, before any run; see 16_benchmark_baselines.py and
17_real_baselines.py).

Baselines (each compared with the proposed test under the same null and the same decision rule):
  H_whittle   |dH| of the deseasonalised log series, local Whittle estimator (Robinson 1995),
              bandwidth m = floor(n^0.65)
  H_wavelet   |dH|, Abry-Veitch wavelet estimator alone
  H_dfa       |dH|, DFA-1 alone
  MSMMD_s     unbiased MMD^2 of 32-point windows of the standardised log series aggregated by block
              means over s intervals, s in MS_SCALES (10 min, 1 h, 6 h at 10-min data); the
              multi-scale test combines the three scales by a Bonferroni min-p
  C2ST_LR,    classifier two-sample test (Lopez-Paz and Oquab 2017): one-day windows of the
  C2ST_GB     reference and of the candidate, 48 block means of the standardised log series plus the
              day of week; 5-fold cross-validated accuracy of logistic regression (LR) or gradient
              boosting (GB); larger accuracy = more distinguishable
Estimator variants for the sensitivity analysis:
  alpha_k1, alpha_k5   relative Hill tail-index difference with the top 1 % and 5 % (main: 2 %)
QoS statistics of a fluid queue (utilisation-matched capacity c = mean(x)/rho):
  mean backlog and 99th-percentile backlog in units of the mean load per interval, and the
  overflow probability P(b > B) for a buffer of one hour of mean load.
"""
import numpy as np
from scipy import optimize
from .config import WEEK, SLOTS_PER_DAY, RHOS
from .estimators import hurst_dfa, hurst_wavelet, hill  # noqa: F401 (hill re-exported)
from .series_criteria import deseasonalised_log

MS_SCALES = (1, 4, 24) if SLOTS_PER_DAY == 96 else (1, 6, 36)   # 15-min data: 15 min, 1 h, 6 h
HILL_FRACS = {"alpha_k1": 0.01, "alpha_k5": 0.05}
C2ST_BINS = 48
ALPHA_ERR_CAP = 10.0


# ---------------------------------------------------------------- Hurst estimators
def hurst_whittle(x, power=0.65):
    """Local Whittle estimator of H (Robinson 1995) from the first m = n^power Fourier frequencies."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    m = int(np.floor(n ** power))
    f = np.fft.rfft(x)[1:m + 1]
    I = (np.abs(f) ** 2) / (2 * np.pi * n)
    lam = 2 * np.pi * np.arange(1, m + 1) / n
    llam = np.log(lam).mean()

    def R(H):
        return np.log(np.mean(lam ** (2 * H - 1) * I)) - (2 * H - 1) * llam
    return float(optimize.minimize_scalar(R, bounds=(0.01, 1.49), method="bounded").x)


H_VARIANTS = {"H_dfa": hurst_dfa, "H_wavelet": hurst_wavelet, "H_whittle": hurst_whittle}


def reference_extra(ref, rng):
    """Reference statistics of the baselines (computed once per reference period)."""
    r = deseasonalised_log(ref)
    out = {k: f(r) for k, f in H_VARIANTS.items()}
    for k, fr in HILL_FRACS.items():
        out[k] = hill(np.asarray(ref, float), frac=fr)
    ly = np.log1p(np.maximum(np.asarray(ref, float), 0))
    out["lmu"], out["lsd"] = ly.mean(), ly.std() + 1e-12
    out["ms"] = {}
    for s in MS_SCALES:
        a = _agg((ly - out["lmu"]) / out["lsd"], s)
        X = _win(a, 32, 300, rng)
        d = np.sqrt(np.maximum(((X[:, None] - X[None]) ** 2).sum(-1), 0))
        out["ms"][s] = (X, float(np.median(d[np.triu_indices(len(X), 1)])) + 1e-12)
    out["c2st"] = _day_features(ref, out["lmu"], out["lsd"])
    return out


def _agg(z, s):
    k = len(z) // s
    return z[:k * s].reshape(k, s).mean(1)


def _win(a, w, m, rng):
    idx = rng.integers(0, len(a) - w, m)
    return np.stack([a[i:i + w] for i in idx])


def _mmd2(X, Y, bw):
    def k(P, Q):
        d = (P ** 2).sum(1)[:, None] + (Q ** 2).sum(1)[None] - 2 * P @ Q.T
        return np.exp(-d / (2 * bw ** 2))
    m, n = len(X), len(Y)
    kxx, kyy, kxy = k(X, X), k(Y, Y), k(X, Y)
    np.fill_diagonal(kxx, 0)
    np.fill_diagonal(kyy, 0)
    return float(kxx.sum() / (m * (m - 1)) + kyy.sum() / (n * (n - 1)) - 2 * kxy.mean())


def _day_features(x, lmu, lsd):
    z = (np.log1p(np.maximum(np.asarray(x, float), 0)) - lmu) / lsd
    nd = len(z) // SLOTS_PER_DAY
    D = z[:nd * SLOTS_PER_DAY].reshape(nd, C2ST_BINS, SLOTS_PER_DAY // C2ST_BINS).mean(2)
    dow = np.eye(7)[np.arange(nd) % 7]
    return np.hstack([D, dow])


def c2st(F_ref, F_c, seed):
    """5-fold cross-validated accuracy of LR and GB classifiers separating reference days from candidate days."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    X = np.vstack([F_ref, F_c])
    y = np.r_[np.ones(len(F_ref)), np.zeros(len(F_c))]
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    lr = cross_val_score(LogisticRegression(C=1.0, max_iter=2000), X, y, cv=cv).mean()
    gb = cross_val_score(HistGradientBoostingClassifier(max_iter=100, random_state=seed), X, y, cv=cv).mean()
    return float(lr), float(gb)


def extra_errors(x, rx, rng, seed):
    """Baseline statistics and estimator variants of a candidate x against the reference stats rx."""
    x = np.maximum(np.asarray(x, float), 0)
    r = deseasonalised_log(x)
    out = {}
    for k, f in H_VARIANTS.items():
        out[k + "_err"] = float(abs(f(r) - rx[k]))
    for k, fr in HILL_FRACS.items():
        a = hill(x, frac=fr)
        out[k + "_err"] = ALPHA_ERR_CAP if not np.isfinite(a) or not np.isfinite(rx[k]) else \
            float(min(abs(a - rx[k]) / rx[k], ALPHA_ERR_CAP))
    z = (np.log1p(x) - rx["lmu"]) / rx["lsd"]
    for s in MS_SCALES:
        Xr, bw = rx["ms"][s]
        Y = _win(_agg(z, s), 32, 300, rng)
        out[f"MSMMD_{s}"] = max(_mmd2(Xr, Y, bw), 0.0)
    out["C2ST_LR"], out["C2ST_GB"] = c2st(rx["c2st"], _day_features(x, rx["lmu"], rx["lsd"]), seed)
    return out


EXTRA = list(k + "_err" for k in H_VARIANTS) + list(k + "_err" for k in HILL_FRACS) + \
    [f"MSMMD_{s}" for s in MS_SCALES] + ["C2ST_LR", "C2ST_GB"]


# ---------------------------------------------------------------- QoS of a fluid queue
def lindley(x, c):
    b = np.empty(len(x))
    v = 0.0
    for t, a in enumerate(x):
        v = v + a - c
        if v < 0.0:
            v = 0.0
        b[t] = v
    return b


def qos(x):
    """Utilisation-matched queue statistics in units of the mean load per interval."""
    x = np.maximum(np.asarray(x, float), 0)
    mu = x.mean() + 1e-12
    out = {}
    buf = mu * SLOTS_PER_DAY / 24          # one hour of mean load
    for rho in RHOS:
        b = lindley(x.tolist(), mu / rho)
        out[f"qmean@{rho}"] = float(b.mean() / mu)
        out[f"q99@{rho}"] = float(np.quantile(b, 0.99) / mu)
        out[f"ovf@{rho}"] = float((b > buf).mean())
    return out


QOS = [f"{k}@{r}" for r in RHOS for k in ("qmean", "q99", "ovf")]


def qos_error(qc, qr):
    """Mean absolute log ratio of the QoS statistics of a candidate and its reference."""
    v = []
    for k in QOS:
        eps = 1e-3
        v.append(abs(np.log((qc[k] + eps) / (qr[k] + eps))))
    return float(np.mean(v))
