"""Stage B2: online adaptive thresholds (no exchangeability between videos needed).

Scores are mapped to quantile space u in [0, 1] with the empirical CDF of the score on
offline videos; a frame is escalated iff u >= tau.

Risk controller (adaptive-conformal style update with probing):
    L_t   = 1[not escalated] * 1[probed] * g_t / q      (unbiased loss estimate)
    tau  <- tau + gamma * (epsilon - L_t)
Because tau only falls on a probed miss, and then by at most gamma/q, tau >= -gamma/q, and
summing the update gives the deterministic bound
    mean_t L_t <= epsilon + (tau_1 + gamma/q) / (gamma * T).

Budget controller (quantile tracking of accurate usage, no labels needed):
    tau  <- tau + gamma_u * (1[escalated_t] - u_star)
"""
from __future__ import annotations

import numpy as np


class QuantileMap:
    """Empirical CDF of offline scores: s -> share of offline scores <= s."""

    def __init__(self, offline_scores: np.ndarray):
        self.sorted = np.sort(np.asarray(offline_scores, float))

    def __call__(self, s: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.sorted, np.asarray(s, float), side="right") / len(self.sorted)


def plugin_tau(u_off: np.ndarray, g_off: np.ndarray, eps: float, grid: int = 2001) -> float:
    """Largest tau whose pooled offline frame loss mean(g * 1[u < tau]) is <= eps."""
    taus = np.linspace(0.0, 1.0 + 1e-9, grid)
    order = np.argsort(u_off, kind="stable")
    us, gs = u_off[order], g_off[order]
    cum = np.concatenate([[0.0], np.cumsum(gs)])
    risk = cum[np.searchsorted(us, taus, side="left")] / len(us)
    ok = np.nonzero(risk <= eps)[0]
    return float(taus[ok.max()]) if len(ok) else 0.0


def risk_controller(u, g, eps: float, q: float, gamma: float, tau0: float, coins: np.ndarray,
                    decay: float = 0.0):
    """Run the online risk controller over one stream.

    decay > 0 uses gamma_t = gamma / t**decay (exploratory variant).
    Returns escalated, probed, loss_estimates, taus (tau before each frame).
    """
    u = np.asarray(u, float).tolist()
    g = np.asarray(g, float).tolist()
    coins = np.asarray(coins, float).tolist()
    T = len(u)
    esc = [False] * T
    probe = [False] * T
    lhat = [0.0] * T
    taus = [0.0] * T
    tau = float(tau0)
    for t in range(T):
        taus[t] = tau
        if u[t] >= tau:
            esc[t] = True
            l = 0.0
        elif coins[t] < q:
            probe[t] = True
            l = g[t] / q
        else:
            l = 0.0
        lhat[t] = l
        step = gamma if decay == 0.0 else gamma / (t + 1) ** decay
        tau += step * (eps - l)
    return np.array(esc), np.array(probe), np.array(lhat), np.array(taus)


def risk_bound(eps: float, q: float, gamma: float, tau0: float, T: int) -> float:
    """Deterministic upper bound on the mean loss estimate (constant step size)."""
    return eps + (max(tau0, 0.0) + gamma / q) / (gamma * T)


def budget_controller(u, u_star: float, gamma_u: float, tau0: float):
    u = np.asarray(u, float).tolist()
    T = len(u)
    esc = [False] * T
    tau = float(tau0)
    for t in range(T):
        e = u[t] >= tau
        esc[t] = e
        tau += gamma_u * ((1.0 if e else 0.0) - u_star)
    return np.array(esc)
