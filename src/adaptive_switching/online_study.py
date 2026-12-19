"""Stage B2 experiment: streams of unseen videos, online controllers vs fixed thresholds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .online import QuantileMap, budget_controller, plugin_tau, risk_bound, risk_controller
from .scores import CONF_FEATURES, Logistic, LowConfidence
from .study import Prepared

PRIMARY = {"scorer": "low_conf", "q": 0.05, "gamma": 0.002}
SENSITIVITY = [{"q": 0.02, "gamma": 0.002}, {"q": 0.1, "gamma": 0.002},
               {"q": 0.05, "gamma": 0.0005}, {"q": 0.05, "gamma": 0.01}]
EPS_GRID = {"anti_uav": (0.002, 0.005, 0.01), "insulators": (0.02, 0.05, 0.1)}
GAMMA_U = 0.01


def stream_metrics(P: Prepared, idx: np.ndarray, acc_ran: np.ndarray) -> dict:
    acc_ran = np.asarray(acc_ran, bool)
    g = P.gain[idx]
    out = {
        "loss": float((g * ~acc_ran).mean()),
        "usage": float(acc_ran.mean()),
        "quality": float(np.where(acc_ran, P.q_acc[idx], P.q_fast[idx]).mean()),
    }
    if P.energy is not None:
        out["energy_j"] = float((P.energy.fast_j[idx] + acc_ran * P.energy.acc_j[idx]).mean())
    return out


def make_streams(P: Prepared, kind: str, n_reps: int, seed: int):
    """Yield (stream_id, offline_mask, stream_frame_index) triples."""
    rng = np.random.default_rng(seed)
    nv = len(P.videos)
    pos = P.df.pos.values
    if kind == "leave_one_out":
        for v in range(nv):
            idx = np.nonzero(P.vcode == v)[0]
            yield v, P.vcode != v, idx[np.argsort(pos[idx], kind="stable")]
    else:  # random half offline, other half concatenated in random order
        for r in range(n_reps):
            perm = rng.permutation(nv)
            off_v, str_v = perm[: nv // 2], perm[nv // 2:]
            parts = []
            for v in str_v:
                idx = np.nonzero(P.vcode == v)[0]
                parts.append(idx[np.argsort(pos[idx], kind="stable")])
            yield r, np.isin(P.vcode, off_v), np.concatenate(parts)


def run_stream(P: Prepared, sid, off: np.ndarray, idx: np.ndarray, eps_grid, n_seeds: int, seed: int,
               exploratory: bool = True) -> list[dict]:
    df = P.df
    rows = []
    T = len(idx)
    g_s = P.gain[idx]
    ce_off, ce_s = P.conf_ema[off], P.conf_ema[idx]
    eps_ce = float((P.gain[off] * ~ce_off).mean())  # pooled frame loss on offline videos
    u_star = float(ce_off.mean())

    def add(method, scorer="-", eps_label="-", eps=np.nan, **kw):
        rows.append({"stream": sid, "method": method, "scorer": scorer, "eps_label": eps_label, "eps": eps,
                     "T": T, "eps_conf_ema_offline": eps_ce, "u_star": u_star, **kw})

    add("fast_only", **stream_metrics(P, idx, np.zeros(T, bool)))
    acc = stream_metrics(P, idx, np.ones(T, bool))
    if P.energy is not None:
        acc["energy_j"] = float(P.energy.acc_j[idx].mean())
    add("accurate_only", **acc)
    add("conf_ema", **stream_metrics(P, idx, ce_s))
    p = float(ce_s.mean())
    rnd = {"loss": (1 - p) * float(g_s.mean()), "usage": p,
           "quality": float(((1 - p) * P.q_fast[idx] + p * P.q_acc[idx]).mean())}
    if P.energy is not None:
        rnd["energy_j"] = float(P.energy.fast_j[idx].mean() + p * P.energy.acc_j[idx].mean())
    add("random@conf_ema_usage", **rnd)

    scorers = {"low_conf": LowConfidence()}
    lr = Logistic(CONF_FEATURES, "lr_conf")
    lr.fit(df[off])
    scorers["lr_conf"] = lr
    targets = [("conf_ema_offline", eps_ce)] + [(f"{e:g}", e) for e in eps_grid]
    for name, sc in scorers.items():
        s_off = sc.score(df[off])
        s_str = sc.score(df.iloc[idx])
        qmap = QuantileMap(s_off)
        u_off, u_s = qmap(s_off), qmap(s_str)

        # Budget controller and fixed-quantile baseline at conf_ema's offline usage.
        tau_b = 1.0 - u_star
        add("budget_fixed", name, **stream_metrics(P, idx, u_s >= tau_b))
        add("budget_online", name, **stream_metrics(P, idx, budget_controller(u_s, u_star, GAMMA_U, tau_b)))

        tlist = targets if name == PRIMARY["scorer"] else targets[:1]
        for label, eps in tlist:
            tau1 = plugin_tau(u_off, P.gain[off], eps)
            add("plugin_fixed", name, label, eps, tau1=tau1, **stream_metrics(P, idx, u_s >= tau1))
            configs = [dict(PRIMARY)]
            if name == PRIMARY["scorer"] and label == "conf_ema_offline":
                configs += [dict(PRIMARY, **c) for c in SENSITIVITY]
                if exploratory:
                    configs += [dict(PRIMARY, warm=False), dict(PRIMARY, decay=0.6, gamma=0.05)]
            for cfg in configs:
                warm = cfg.get("warm", True)
                decay = cfg.get("decay", 0.0)
                t0 = tau1 if warm else 0.0
                for k in range(n_seeds):
                    coins = np.random.default_rng([seed, int(sid), k]).random(T)
                    esc, probe, lhat, taus = risk_controller(u_s, g_s, eps, cfg["q"], cfg["gamma"], t0, coins, decay)
                    m = stream_metrics(P, idx, esc | probe)
                    tag = ("online_risk" + ("" if warm else "_coldstart") + (f"_decay{decay:g}" if decay else ""))
                    bound = risk_bound(eps, cfg["q"], cfg["gamma"], t0, T) if not decay else np.nan
                    add(tag, name, label, eps, q=cfg["q"], gamma=cfg["gamma"], seed=k, tau1=t0,
                        mean_lhat=float(lhat.mean()), bound=bound,
                        bound_ok=bool(lhat.mean() <= bound + 1e-12) if not decay else np.nan,
                        probe_rate=float(probe.mean()), esc_rate=float(esc.mean()),
                        tau_end=float(taus[-1]) if T else np.nan, **m)
    return rows


def run_online_study(P: Prepared, kind: str, n_reps: int, eps_grid, n_seeds: int, seed: int = 2026,
                     progress: bool = True) -> pd.DataFrame:
    rows = []
    for i, (sid, off, idx) in enumerate(make_streams(P, kind, n_reps, seed)):
        rows.extend(run_stream(P, sid, off, idx, eps_grid, n_seeds, seed))
        if progress and (i + 1) % 20 == 0:
            print(f"  stream {i + 1}", flush=True)
    return pd.DataFrame(rows)


def check_b2(res: pd.DataFrame) -> dict:
    cost = "energy_j" if "energy_j" in res.columns and res.energy_j.notna().any() else "usage"
    P_ = PRIMARY
    prim = res[(res.method == "online_risk") & (res.scorer == P_["scorer"]) & (res.q == P_["q"]) &
               (res.gamma == P_["gamma"]) & (res.eps_label == "conf_ema_offline")]
    fixed = res[(res.method == "plugin_fixed") & (res.scorer == P_["scorer"]) & (res.eps_label == "conf_ema_offline")]
    ce = res[res.method == "conf_ema"].set_index("stream")
    bud = res[(res.method == "budget_online") & (res.scorer == "low_conf")].set_index("stream")

    # per stream: average over probe seeds first, so every stream weighs the same
    pm = prim.groupby("stream").agg(loss=("loss", "mean"), eps=("eps", "first"), q=("quality", "mean"),
                                    c=(cost, "mean"))
    within_share = float((prim.loss <= prim.eps + 1e-12).mean())  # over all (stream, seed) runs
    fixed_share = float((fixed.loss <= fixed.eps + 1e-12).mean())
    c0 = bool(prim.bound_ok.astype(bool).all() and
              res[res.method == "online_risk"].bound_ok.astype(bool).all())
    c1 = bool(pm.loss.mean() <= pm.eps.mean() + 1e-12 and within_share >= fixed_share)
    c2_cost = float(pm.c.mean()) <= float(ce.loc[pm.index, cost].mean())
    c2_q = float(pm.q.mean()) >= float(ce.loc[pm.index, "quality"].mean())
    rel = (bud.usage - bud.u_star).abs() / bud.u_star
    c3_usage = float((rel <= 0.10).mean())
    c3_q = float(bud.quality.mean()) >= float(ce.loc[bud.index, "quality"].mean())
    return {
        "cost_metric": cost,
        "B2_C0_bound_holds_all_runs": c0,
        "B2_C1_risk_tracking": {
            "pass": c1, "mean_realised_loss": float(pm.loss.mean()), "mean_epsilon": float(pm.eps.mean()),
            "share_runs_loss_le_eps_online": within_share, "share_streams_loss_le_eps_fixed_plugin": fixed_share},
        "B2_C2_efficiency": {
            "pass": bool(c2_cost and c2_q), f"online_mean_{cost}": float(pm.c.mean()),
            f"conf_ema_mean_{cost}": float(ce.loc[pm.index, cost].mean()),
            "online_mean_quality": float(pm.q.mean()), "conf_ema_mean_quality": float(ce.loc[pm.index, "quality"].mean())},
        "B2_C3_budget": {
            "pass": bool(c3_usage >= 0.95 and c3_q), "share_streams_usage_within_10pct": c3_usage,
            "mean_usage": float(bud.usage.mean()), "mean_u_star": float(bud.u_star.mean()),
            f"budget_mean_{cost}": float(bud[cost].mean()), f"conf_ema_mean_{cost}": float(ce.loc[bud.index, cost].mean()),
            "budget_mean_quality": float(bud.quality.mean()), "conf_ema_mean_quality": float(ce.loc[bud.index, "quality"].mean())},
    }


def summarize_b2(res: pd.DataFrame) -> pd.DataFrame:
    res = res.copy()
    for c in ["q", "gamma"]:
        if c not in res:
            res[c] = np.nan
    res["within_eps"] = np.where(res.eps.notna(), (res.loss <= res.eps + 1e-12).astype(float), np.nan)
    keys = ["method", "scorer", "eps_label", "q", "gamma"]
    cols = [c for c in ["loss", "eps", "usage", "energy_j", "quality", "within_eps", "probe_rate", "mean_lhat",
                        "bound_ok"] if c in res.columns]
    res["bound_ok"] = res.get("bound_ok", pd.Series(np.nan, index=res.index)).astype(float)
    out = res.groupby(keys, dropna=False)[cols].mean()
    out["n_runs"] = res.groupby(keys, dropna=False).size()
    return out.reset_index()
