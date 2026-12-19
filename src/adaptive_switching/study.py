"""Repeated video-level splits: calibrate on some videos, evaluate on unseen ones."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .conf_ema import ConfEmaParams, replay
from .energy import CascadeEnergy, cascade_energy_for
from .risk import (crc_index, ltt_index, plugin_index, pooled_risk_curve,
                   threshold_grid, unit_loss_curves)
from .scores import add_features, make_scorers

EPS_GRID = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1)
CALIBRATORS = {"plugin": plugin_index, "crc": crc_index, "ltt": ltt_index}
PRIMARY = ("ltt", "lr_conf")


@dataclass
class Prepared:
    df: pd.DataFrame
    vcode: np.ndarray  # integer video id per frame
    videos: np.ndarray  # video names, index = vcode
    gain: np.ndarray
    q_fast: np.ndarray
    q_acc: np.ndarray
    agree_fast: np.ndarray
    conf_ema: np.ndarray  # thesis decisions as recorded (= exact replay of the thesis stream), bool
    conf_ema_reset: np.ndarray  # variant: EMA and limiter reset at every video start
    energy: CascadeEnergy | None


def prepare(df: pd.DataFrame, params: ConfEmaParams = ConfEmaParams()) -> Prepared:
    df = add_features(df.sort_values(["video", "pos"]).reset_index(drop=True), params)
    # Baseline = the thesis' own decisions. In the Anti-UAV run the thesis processed all
    # sequences as one stream, so EMAs carried over between sequences; replaying the full
    # stream reproduces these decisions exactly (tests/test_data_and_study.py).
    ce = df.rec_conf_ema.values.astype(bool)
    ce_reset = np.zeros(len(df), dtype=bool)
    for _, g in df.groupby("video", sort=False):
        ce_reset[g.index.values] = replay(g.fast_conf.values, params, frame_idx=g.pos.values)
    videos, vcode = np.unique(df.video.values, return_inverse=True)
    return Prepared(df, vcode, videos, df.gain.values.astype(float), df.q_fast.values.astype(float),
                    df.q_acc.values.astype(float), df.agree_fast.values.astype(float), ce, ce_reset,
                    cascade_energy_for(df.domain.values))


def video_mean(x: np.ndarray, vcode: np.ndarray) -> float:
    """Mean over videos of the per-video mean of x (every video weighs the same)."""
    _, inv = np.unique(vcode, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    cnt = np.bincount(inv)
    return float(np.mean(sums / cnt))


def policy_metrics(P: Prepared, m: np.ndarray, esc: np.ndarray, proxy: bool = False) -> dict:
    esc = np.asarray(esc, bool)
    g = P.gain[m]
    loss = g * (~esc)
    out = {
        "risk_video": video_mean(loss, P.vcode[m]),
        "risk_frame": float(loss.mean()),
        "usage": float(esc.mean()),
        "quality": float(np.where(esc, P.q_acc[m], P.q_fast[m]).mean()),
    }
    if not np.all(np.isnan(P.agree_fast[m])):
        out["agreement"] = float(np.where(esc, 1.0, P.agree_fast[m]).mean())
    if P.energy is not None:
        e = CascadeEnergy(P.energy.fast_j[m], P.energy.acc_j[m])
        out["energy_j"] = e.mean(esc, proxy)
    return out


def split_videos(n_videos: int, n_train: int, n_cal: int, rng: np.random.Generator):
    perm = rng.permutation(n_videos)
    return perm[:n_train], perm[n_train:n_train + n_cal], perm[n_train + n_cal:]


def top_k(score: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Escalate the k highest-scoring frames; ties broken at random."""
    esc = np.zeros(len(score), bool)
    if k > 0:
        order = np.lexsort((rng.random(len(score)), -score))
        esc[order[:k]] = True
    return esc


def run_split(P: Prepared, split_id: int, n_train: int, n_cal: int, seed: int,
              eps_grid=EPS_GRID, delta: float = 0.05) -> list[dict]:
    rng = np.random.default_rng([seed, split_id])
    tr_v, ca_v, te_v = split_videos(len(P.videos), n_train, n_cal, rng)
    tr, ca, te = (np.isin(P.vcode, v) for v in (tr_v, ca_v, te_v))
    df = P.df
    rows: list[dict] = []

    def add(method, scorer="-", eps_label="-", eps=np.nan, **metrics):
        rows.append({"split": split_id, "method": method, "scorer": scorer, "eps_label": eps_label,
                     "eps": eps, **metrics})

    # Reference policies on the test videos.
    n_te = int(te.sum())
    add("fast_only", **policy_metrics(P, te, np.zeros(n_te, bool)))
    acc = policy_metrics(P, te, np.ones(n_te, bool))
    if P.energy is not None:  # accurate model alone, no fast pass in front of it
        acc["energy_j"] = float(P.energy.acc_j[te].mean())
    add("accurate_only", **acc)
    ce_te = P.conf_ema[te]
    add("conf_ema", **policy_metrics(P, te, ce_te))
    add("conf_ema_reset", **policy_metrics(P, te, P.conf_ema_reset[te]))
    eps_ce = video_mean(P.gain[ca] * (~P.conf_ema[ca]), P.vcode[ca])
    p = float(ce_te.mean())
    k = int(round(p * n_te))

    # Random escalation at conf_ema's usage: exact expectation, per-frame probability p.
    g_te = P.gain[te]
    rnd = {
        "risk_video": (1 - p) * video_mean(g_te, P.vcode[te]),
        "risk_frame": (1 - p) * float(g_te.mean()),
        "usage": p,
        "quality": float(((1 - p) * P.q_fast[te] + p * P.q_acc[te]).mean()),
    }
    if not np.all(np.isnan(P.agree_fast[te])):
        rnd["agreement"] = float(((1 - p) * P.agree_fast[te] + p).mean())
    if P.energy is not None:
        rnd["energy_j"] = float(P.energy.fast_j[te].mean() + p * P.energy.acc_j[te].mean())
    add("random@conf_ema_usage", **rnd)
    add("oracle@conf_ema_usage", **policy_metrics(P, te, top_k(g_te, k, rng)))

    y_te = (g_te > 0).astype(int)
    for scorer in make_scorers():
        scorer.fit(df[tr])
        s_ca = scorer.score(df[ca])
        s_te = scorer.score(df[te])
        auroc = float(roc_auc_score(y_te, s_te)) if 0 < y_te.sum() < len(y_te) else np.nan
        add("rank@conf_ema_usage", scorer.name, auroc=auroc,
            **policy_metrics(P, te, top_k(s_te, k, rng), scorer.uses_texture))

        T = threshold_grid(s_ca)
        curves, _ = unit_loss_curves(s_ca, P.gain[ca], P.vcode[ca], T)
        r_video = curves.mean(axis=0)
        n_units = curves.shape[0]
        r_frame = pooled_risk_curve(s_ca, P.gain[ca], T)
        targets = [("conf_ema_cal", eps_ce)] + [(f"{e:g}", e) for e in eps_grid]
        for label, eps in targets:
            for cname, fn in CALIBRATORS.items():
                kw = {"delta": delta} if cname == "ltt" else {}
                idx = fn(r_video, n_units, eps, **kw)
                esc = s_te >= T[idx]
                add(cname, scorer.name, label, eps, cal_risk=float(r_video[idx]),
                    fallback_all=bool(idx == 0), **policy_metrics(P, te, esc, scorer.uses_texture))
            if scorer.name == PRIMARY[1]:
                # Ablation: same LTT, but every calibration frame counted as an independent unit.
                idx = ltt_index(r_frame, int(ca.sum()), eps, delta)
                esc = s_te >= T[idx]
                add("ltt_frame_units", scorer.name, label, eps, cal_risk=float(r_frame[idx]),
                    fallback_all=bool(idx == 0), **policy_metrics(P, te, esc, scorer.uses_texture))
    for r in rows:
        r["eps_conf_ema_cal"] = eps_ce
        r["n_test_videos"] = len(te_v)
        r["n_test_frames"] = n_te
    return rows


def run_study(P: Prepared, n_splits: int, n_train: int, n_cal: int, seed: int = 2026,
              delta: float = 0.05, progress: bool = True) -> pd.DataFrame:
    rows = []
    for i in range(n_splits):
        rows.extend(run_split(P, i, n_train, n_cal, seed, delta=delta))
        if progress and (i + 1) % 50 == 0:
            print(f"  split {i + 1}/{n_splits}", flush=True)
    return pd.DataFrame(rows)


def full_data_reference(P: Prepared) -> dict:
    """Whole-dataset numbers (no split): sanity anchors that must match the thesis."""
    allm = np.ones(len(P.df), bool)
    out = {
        "n_frames": int(len(P.df)),
        "n_videos": int(len(P.videos)),
        "frames_where_accurate_helps": int((P.gain > 0).sum()),
        "videos_where_accurate_helps": int(len(np.unique(P.vcode[P.gain > 0]))),
        "fast_only": policy_metrics(P, allm, np.zeros(len(P.df), bool)),
        "accurate_only": {**policy_metrics(P, allm, np.ones(len(P.df), bool)),
                          **({"energy_j": P.energy.accurate_only()} if P.energy is not None else {})},
        "escalate_all_cascade": policy_metrics(P, allm, np.ones(len(P.df), bool)),
        "conf_ema_recorded_thesis_stream": policy_metrics(P, allm, P.conf_ema),
        "conf_ema_per_video_reset": policy_metrics(P, allm, P.conf_ema_reset),
        "oracle_min_usage_zero_loss": float((P.gain > 0).mean()),
    }
    return out


def summarize(res: pd.DataFrame, delta: float = 0.05) -> pd.DataFrame:
    """Mean over splits per method/scorer/eps, plus the coverage rate for calibrated methods."""
    metric_cols = [c for c in ["risk_video", "risk_frame", "usage", "energy_j", "quality", "agreement",
                               "auroc", "fallback_all"] if c in res.columns]
    res = res.copy()
    eps_eff = np.where(res.eps_label == "conf_ema_cal", res.eps_conf_ema_cal, res.eps)
    res["covered"] = np.where(np.isnan(eps_eff), np.nan, (res.risk_video <= eps_eff + 1e-12).astype(float))
    res["covered_frame"] = np.where(np.isnan(eps_eff), np.nan, (res.risk_frame <= eps_eff + 1e-12).astype(float))
    agg = res.groupby(["method", "scorer", "eps_label"], dropna=False)[metric_cols + ["covered", "covered_frame"]]
    out = agg.mean()
    out["n_splits"] = agg.size()
    for c in ["energy_j", "quality", "risk_video", "usage"]:
        if c in res.columns:
            out[c + "_sd"] = res.groupby(["method", "scorer", "eps_label"], dropna=False)[c].std()
    return out.reset_index()
