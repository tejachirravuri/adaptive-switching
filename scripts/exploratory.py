"""Exploratory analyses (NOT pre-registered; reported as exploratory).

E1  Why does conf_ema rank frames worse than current-frame confidence?
    Decompose: signal (confidence level vs EMA drop) x timing (current vs previous frame)
    x temporal smoothing (min dwell 10 frames, EMA of the score). Whole dataset, quality
    interpolated at fixed accurate-usage levels.
E2  Energy-budget sweep: the online budget controller (low_conf) on streams of unseen
    videos, for several budgets, against conf_ema and a fixed threshold.
E3  How often does each policy escalate frames where the accurate model is WORSE?

    python scripts/exploratory.py --dataset anti_uav_yolov8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score

from adaptive_switching import data, online_study, study
from adaptive_switching.conf_ema import ema_signals
from adaptive_switching.online import QuantileMap, budget_controller

USAGES = (0.02, 0.05, 0.1, 0.164, 0.2, 0.3, 0.5)


def per_video(P, fn):
    out = np.empty(len(P.df))
    for _, g in P.df.groupby("video", sort=False):
        out[g.index.values] = fn(g)
    return out


def lagged(x_by_video):
    return np.r_[x_by_video[:1], x_by_video[:-1]]


def ema(x, beta=0.3):
    y = np.empty(len(x))
    m = x[0] if len(x) else 0.0
    for i, v in enumerate(x):
        m = beta * v + (1 - beta) * m
        y[i] = m
    return y


def with_dwell(P, esc, dwell):
    out = esc.copy()
    for _, g in P.df.groupby("video", sort=False):
        idx = g.index.values
        e = esc[idx]
        o = np.zeros(len(idx), bool)
        hold = 0
        for i in range(len(idx)):
            if e[i]:
                hold = dwell
            if hold > 0:
                o[i] = True
                hold -= 1
        out[idx] = o
    return out


def curve(P, score, dwell=0, n=120):
    """Quality vs usage when escalating score >= threshold (optionally with min dwell)."""
    qs = np.unique(np.quantile(score, np.linspace(0, 1, n)))
    rows = []
    for t in qs:
        esc = score >= t
        if dwell:
            esc = with_dwell(P, esc, dwell)
        rows.append({"usage": esc.mean(), "quality": np.where(esc, P.q_acc, P.q_fast).mean(),
                     "harm_share": float((esc & (P.q_acc < P.q_fast)).sum() / max(esc.sum(), 1)),
                     "help_caught": float((esc & (P.q_acc > P.q_fast)).sum() / max((P.q_acc > P.q_fast).sum(), 1))})
    return pd.DataFrame(rows).sort_values("usage")


def at_usages(c, usages=USAGES):
    c = c.groupby("usage", as_index=False).max().sort_values("usage")
    return {f"{u:g}": float(np.interp(u, c.usage, c.quality)) for u in usages}


def e1(P):
    df = P.df
    conf = df.fast_conf.values
    low = 1 - conf
    low_lag = per_video(P, lambda g: 1 - lagged(g.fast_conf.values))
    low_ema = per_video(P, lambda g: ema(1 - g.fast_conf.values))
    drop_lag = df.conf_drop.values  # thesis signal (per-video EMAs, frame k uses conf k-1)
    # same drop signal but including the current frame's confidence
    def drop_cur(g):
        c = g.fast_conf.values
        f, s = ema(c, 0.3), ema(c, 0.02)
        return np.maximum(0, (s - f) / (s + 1e-9))
    drop_now = per_video(P, drop_cur)
    variants = {}
    if df.dataset.iloc[0].startswith("anti_uav"):
        # the thesis ran Anti-UAV as one stream: EMAs continue across sequences (no settling artefact)
        st = np.argsort(df.image_idx.values, kind="stable")
        _, _, d = ema_signals(df.fast_conf.values[st])
        drop_stream = np.empty(len(df))
        drop_stream[st] = d
        variants["conf_drop (previous frame, thesis stream EMA)"] = (drop_stream, 0)
    variants.update({
        "low_conf (current frame)": (low, 0),
        "low_conf (previous frame)": (low_lag, 0),
        "low_conf EMA (current, beta 0.3)": (low_ema, 0),
        "low_conf + min dwell 10": (low, 10),
        "conf_drop (previous frame, thesis signal)": (drop_lag, 0),
        "conf_drop (current frame)": (drop_now, 0),
        "conf_drop (previous) + min dwell 10": (drop_lag, 10),
    })
    rows, curves = [], []
    for name, (s, dw) in variants.items():
        c = curve(P, s, dw)
        curves.append(c.assign(variant=name))
        y = (P.gain > 0).astype(int)
        rows.append({"variant": name, "auroc": float(roc_auc_score(y, s)), **at_usages(c)})
    ce = P.conf_ema
    rows.append({"variant": "conf_ema as run in the thesis (single point)",
                 "usage": float(ce.mean()), "quality": float(np.where(ce, P.q_acc, P.q_fast).mean())})
    rnd = {f"{u:g}": float(((1 - u) * P.q_fast + u * P.q_acc).mean()) for u in USAGES}
    rows.append({"variant": "random", **rnd})
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True)


def e2(P, kind, reps, seed, budgets=(0.05, 0.1, 0.2, 0.3, 0.5)):
    rows = []
    for sid, off, idx in online_study.make_streams(P, kind, reps, seed):
        s_off, s_str = 1 - P.df.fast_conf.values[off], 1 - P.df.fast_conf.values[idx]
        qm = QuantileMap(s_off)
        u_s = qm(s_str)
        ce = online_study.stream_metrics(P, idx, P.conf_ema[idx])
        for b in budgets:
            on = online_study.stream_metrics(P, idx, budget_controller(u_s, b, 0.01, 1 - b))
            fx = online_study.stream_metrics(P, idx, u_s >= 1 - b)
            rows.append({"stream": sid, "budget": b, "method": "budget_online", **on})
            rows.append({"stream": sid, "budget": b, "method": "budget_fixed", **fx})
        rows.append({"stream": sid, "budget": np.nan, "method": "conf_ema", **ce})
    r = pd.DataFrame(rows)
    r["usage_err_rel"] = (r.usage - r.budget).abs() / r.budget
    agg = r.groupby(["method", "budget"], dropna=False).agg(
        usage=("usage", "mean"), quality=("quality", "mean"),
        within_10pct=("usage_err_rel", lambda x: float((x <= 0.10).mean()) if x.notna().any() else np.nan),
        usage_sd=("usage", "std"), **({"energy_j": ("energy_j", "mean")} if "energy_j" in r else {}))
    return r, agg.reset_index()


def plot(curves, table, ref_point, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, c in curves.groupby("variant"):
        ls = "--" if "previous" in name else "-"
        ax.plot(c.usage, c.quality, ls=ls, lw=1.4, label=name)
    ax.scatter([ref_point[0]], [ref_point[1]], marker="*", s=140, color="k", zorder=5, label="conf_ema (thesis)")
    ax.set_xscale("log")
    ax.set_xlim(0.005, 1)
    ax.set_xlabel("accurate-model usage (log)")
    ax.set_ylabel("quality")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/exploratory")
    args = ap.parse_args()
    P = study.prepare(data.load(args.dataset, cache_dir="data_cache"))
    out = Path(args.out) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    t1, curves = e1(P)
    t1.to_csv(out / "e1_signal_ablation.csv", index=False, float_format="%.5g")
    curves.to_csv(out / "e1_curves.csv", index=False, float_format="%.5g")
    plot(curves, t1, (P.conf_ema.mean(), np.where(P.conf_ema, P.q_acc, P.q_fast).mean()),
         out / "fig_e1_signal_ablation.png", f"{args.dataset} (exploratory): which part of the signal matters?")
    kind = "leave_one_out" if args.dataset == "insulators" else "half_concat"
    runs, agg = e2(P, kind, args.reps, args.seed)
    runs.to_csv(out / "e2_budget_runs.csv.gz", index=False, float_format="%.6g")
    agg.to_csv(out / "e2_budget_sweep.csv", index=False, float_format="%.5g")
    # E3: harm share of each policy's escalations at conf_ema's usage
    harm = {}
    hurt = P.q_acc < P.q_fast
    k = int(round(P.conf_ema.mean() * len(P.df)))
    for name, s in {"low_conf": 1 - P.df.fast_conf.values, "conf_drop": P.df.conf_drop.values}.items():
        esc = study.top_k(s, k, np.random.default_rng(0))
        harm[name] = {"escalations": int(esc.sum()), "on_frames_where_accurate_is_worse": int((esc & hurt).sum()),
                      "on_frames_where_accurate_helps": int((esc & (P.gain > 0)).sum())}
    harm["conf_ema"] = {"escalations": int(P.conf_ema.sum()), "on_frames_where_accurate_is_worse": int((P.conf_ema & hurt).sum()),
                        "on_frames_where_accurate_helps": int((P.conf_ema & (P.gain > 0)).sum())}
    harm["totals"] = {"frames": int(len(P.df)), "accurate_worse": int(hurt.sum()), "accurate_helps": int((P.gain > 0).sum())}
    (out / "e3_harm.json").write_text(json.dumps(harm, indent=2))
    pd.set_option("display.width", 200)
    print(t1.round(4).to_string(index=False))
    print(agg.round(4).to_string(index=False))
    print(json.dumps(harm, indent=1))


if __name__ == "__main__":
    main()
