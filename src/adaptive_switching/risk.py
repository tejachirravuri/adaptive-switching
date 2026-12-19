"""Threshold calibration with and without statistical guarantees.

Policy: escalate frame i iff score_i >= t. Per-frame loss g_i * 1[score_i < t] is
non-decreasing in t, so the risk R(t) is monotone and t can be scanned in order
from the safest (t = -inf, escalate everything, loss exactly 0) upwards.

Unit of calibration: one video. Its loss is the mean frame loss in that video, a
number in [0, 1] (bound B = 1). Videos, not frames, are treated as exchangeable.

- plug-in:   largest t with empirical risk <= eps. No guarantee.
- CRC:       Conformal Risk Control (Angelopoulos, Bates, Fisch, Lei, Schuster, 2022):
             largest t with (n * Rhat(t) + B) / (n + 1) <= eps.  E[R_test] <= eps.
- LTT:       Learn-then-Test (Angelopoulos, Bates, Candes, Jordan, Lei, 2021) with
             Hoeffding-Bentkus p-values (Bates et al., RCPS, 2021) and fixed-sequence
             testing from safe to aggressive: P(R(t_hat) <= eps) >= 1 - delta.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom


def threshold_grid(scores: np.ndarray, n_levels: int = 400) -> np.ndarray:
    """Ascending candidate thresholds from calibration scores, with -inf and +inf ends."""
    s = np.asarray(scores, float)
    qs = np.unique(np.quantile(s, np.linspace(0, 1, n_levels)))
    # thresholds just above each quantile value, so "score >= t" is a clean cut
    cuts = np.unique(np.concatenate([qs, np.nextafter(qs, np.inf)]))
    return np.concatenate([[-np.inf], cuts, [np.inf]])


def unit_loss_curves(scores, gains, units, thresholds):
    """Matrix [n_units, n_thresholds] of mean loss per unit, plus unit order."""
    scores, gains, units = map(np.asarray, (scores, gains, units))
    uniq = np.unique(units)
    out = np.empty((len(uniq), len(thresholds)))
    for i, u in enumerate(uniq):
        m = units == u
        s, g = scores[m], gains[m]
        order = np.argsort(s, kind="stable")
        s, g = s[order], g[order]
        cum = np.concatenate([[0.0], np.cumsum(g)])
        k = np.searchsorted(s, thresholds, side="left")  # number of frames with score < t
        out[i] = cum[k] / len(s)
    return out, uniq


def hb_pvalue(rhat: float, alpha: float, n: int) -> float:
    """Hoeffding-Bentkus p-value for H0: R > alpha, losses in [0, 1] (Bates et al. 2021)."""
    if rhat >= alpha:
        return 1.0
    a = min(rhat, alpha)

    def h1(x, y):
        x = min(max(x, 1e-300), 1 - 1e-16)
        return x * np.log(x / y) + (1 - x) * np.log((1 - x) / (1 - y))

    p_hoeff = np.exp(-n * h1(a, alpha)) if a > 0 else (1 - alpha) ** n
    p_bentkus = np.e * binom.cdf(np.ceil(n * rhat), n, alpha)
    return float(min(1.0, p_hoeff, p_bentkus))


def plugin_index(risk: np.ndarray, n: int, eps: float) -> int:
    """risk: empirical risk per threshold (mean over n units)."""
    ok = np.nonzero(np.asarray(risk) <= eps)[0]
    return int(ok.max()) if len(ok) else 0


def crc_index(risk: np.ndarray, n: int, eps: float, B: float = 1.0) -> int:
    ok = np.nonzero((n * np.asarray(risk) + B) / (n + 1) <= eps)[0]
    # R is monotone, so the feasible set is a prefix; index 0 (escalate all) has loss 0.
    return int(ok.max()) if len(ok) else 0


def ltt_index(risk: np.ndarray, n: int, eps: float, delta: float = 0.05) -> int:
    """Fixed-sequence test from the safest threshold; stop at the first non-rejection.

    Index 0 (t = -inf) escalates every frame and has loss exactly 0, so it is valid
    without a test and is the fallback.
    """
    best = 0
    for j in range(1, len(risk)):
        if hb_pvalue(float(risk[j]), eps, n) <= delta:
            best = j
        else:
            break
    return best


def pooled_risk_curve(scores, gains, thresholds) -> np.ndarray:
    """Risk per threshold when every frame is its own unit (used only in the ablation)."""
    s = np.asarray(scores, float)
    order = np.argsort(s, kind="stable")
    s, g = s[order], np.asarray(gains, float)[order]
    cum = np.concatenate([[0.0], np.cumsum(g)])
    return cum[np.searchsorted(s, thresholds, side="left")] / len(s)


def min_units_for(eps: float, rhat: float, delta: float = 0.05, n_max: int = 200_000) -> int:
    """Smallest n for which LTT/HB can certify risk <= eps when the empirical risk is rhat.

    Returns -1 if no n <= n_max works. Linear scan after a doubling search, because the
    Bentkus term is not monotone in n (it uses ceil(n * rhat)).
    """
    hi = 1
    while hb_pvalue(rhat, eps, hi) > delta:
        hi *= 2
        if hi > n_max:
            return -1
    for n in range(max(1, hi // 2), hi + 1):
        if hb_pvalue(rhat, eps, n) <= delta:
            return n
    return hi
