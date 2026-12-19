"""Energy-quality curves, figures and the pre-declared criteria check."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .energy import PROXY_ENERGY_J
from .risk import min_units_for
from .scores import make_scorers
from .study import EPS_GRID, PRIMARY, Prepared, policy_metrics


def out_of_fold_scores(P: Prepared, n_folds: int = 5) -> dict[str, np.ndarray]:
    """Scores for every frame; learned scorers are fit on other videos (GroupKFold)."""
    df = P.df
    out = {}
    for sc in make_scorers():
        if not sc.needs_training:
            out[sc.name] = sc.score(df)
            continue
        s = np.empty(len(df))
        for tr, te in GroupKFold(n_splits=min(n_folds, len(P.videos))).split(df, groups=P.vcode):
            sc.fit(df.iloc[tr])
            s[te] = sc.score(df.iloc[te])
        out[sc.name] = s
    return out


def tradeoff_curve(P: Prepared, score: np.ndarray, proxy: bool = False, n_points: int = 300,
                   seed: int = 0) -> pd.DataFrame:
    """Escalate the top-k frames by score, for k from 0 to N."""
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(score)), -np.asarray(score)))
    N = len(score)
    dq = (P.q_acc - P.q_fast)[order]
    gl = P.gain[order]
    ks = np.unique(np.linspace(0, N, n_points).round().astype(int))
    cq = np.concatenate([[0.0], np.cumsum(dq)])
    cg = np.concatenate([[0.0], np.cumsum(gl)])
    rows = {"usage": ks / N,
            "quality": (P.q_fast.sum() + cq[ks]) / N,
            "risk_frame": (P.gain.sum() - cg[ks]) / N}
    if P.energy is not None:
        ca = np.concatenate([[0.0], np.cumsum(P.energy.acc_j[order])])
        rows["energy_j"] = (P.energy.fast_j.sum() + ca[ks]) / N + (PROXY_ENERGY_J if proxy else 0.0)
    return pd.DataFrame(rows)


def all_curves(P: Prepared) -> pd.DataFrame:
    scores = out_of_fold_scores(P)
    tex = {sc.name: sc.uses_texture for sc in make_scorers()}
    parts = []
    for name, s in scores.items():
        parts.append(tradeoff_curve(P, s, proxy=tex[name]).assign(scorer=name))
    parts.append(tradeoff_curve(P, P.q_acc - P.q_fast).assign(scorer="oracle"))
    return pd.concat(parts, ignore_index=True)


def check_criteria(summary: pd.DataFrame, res: pd.DataFrame, delta: float = 0.05) -> dict:
    method, scorer = PRIMARY
    cost = "energy_j" if "energy_j" in res.columns and res.energy_j.notna().any() else "usage"
    prim = summary[(summary.method == method) & (summary.scorer == scorer)]
    labels = ["conf_ema_cal"] + [f"{e:g}" for e in EPS_GRID]
    cover = {lab: float(prim.loc[prim.eps_label == lab, "covered"].iloc[0]) for lab in labels}
    c1 = all(v >= 1 - delta for v in cover.values())

    ce = res[res.method == "conf_ema"].set_index("split")
    pr = res[(res.method == method) & (res.scorer == scorer) & (res.eps_label == "conf_ema_cal")].set_index("split")
    pr = pr.loc[ce.index]
    c2_cost = float(pr[cost].mean()) <= float(ce[cost].mean())
    c2_quality = float(pr.quality.mean()) >= float(ce.quality.mean())

    # Secondary: every calibrated method/scorer at the conf_ema-matched target.
    sec = []
    for (m, s), g in res[(res.eps_label == "conf_ema_cal")].groupby(["method", "scorer"]):
        g = g.set_index("split").loc[ce.index]
        sec.append({
            "method": m, "scorer": s,
            f"mean_{cost}": float(g[cost].mean()), f"conf_ema_mean_{cost}": float(ce[cost].mean()),
            "mean_quality": float(g.quality.mean()), "conf_ema_mean_quality": float(ce.quality.mean()),
            "mean_risk_video": float(g.risk_video.mean()),
            "share_splits_cheaper_and_not_worse": float(((g[cost] <= ce[cost]) & (g.quality >= ce.quality)).mean()),
            "coverage_vs_conf_ema_cal_risk": float((g.risk_video <= g.eps_conf_ema_cal + 1e-12).mean()),
            "fallback_all_rate": float(g.fallback_all.mean()),
        })
    return {
        "primary_method": f"{method} on {scorer} (delta={delta})",
        "cost_metric": cost,
        "C1_guarantee": {"pass": bool(c1), "coverage_by_eps": cover, "required": 1 - delta},
        "C2_efficiency": {
            "pass": bool(c2_cost and c2_quality),
            f"primary_mean_{cost}": float(pr[cost].mean()), f"conf_ema_mean_{cost}": float(ce[cost].mean()),
            "primary_mean_quality": float(pr.quality.mean()), "conf_ema_mean_quality": float(ce.quality.mean()),
            "primary_fallback_to_escalate_all_rate": float(pr.fallback_all.mean()),
        },
        "secondary_at_conf_ema_target": sec,
    }


def sample_size_table(eps_values=EPS_GRID, delta: float = 0.05) -> pd.DataFrame:
    rows = []
    for e in eps_values:
        rows.append({"eps": e, "units_needed_if_cal_risk_0": min_units_for(e, 0.0, delta),
                     "units_needed_if_cal_risk_half_eps": min_units_for(e, e / 2, delta)})
    return pd.DataFrame(rows)


def plot_tradeoff(curves: pd.DataFrame, ref: dict, title: str, path,
                  quality_label: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = "energy_j" if "energy_j" in curves.columns else "usage"
    fig, ax = plt.subplots(figsize=(7.5, 5))
    styles = {"oracle": ("#999999", "--"), "low_conf": ("#1f77b4", "-"), "conf_drop": ("#ff7f0e", "-"),
              "lr_conf": ("#2ca02c", "-"), "lr_conf_texture": ("#9467bd", "-")}
    for name, g in curves.groupby("scorer"):
        c, ls = styles.get(name, ("k", "-"))
        ax.plot(g[x], g.quality, color=c, ls=ls, lw=1.6, label=("oracle (best of both per frame)" if name == "oracle" else f"{name} (out-of-fold scores)"))
    f, a = ref["fast_only"], ref["escalate_all_cascade"]
    ax.plot([f[x], a[x]], [f["quality"], a["quality"]], color="k", ls=":", lw=1, label="random escalation")
    pts = [("fast only", ref["fast_only"], "s"), ("accurate only", ref["accurate_only"], "D"),
           ("conf_ema (thesis)", ref["conf_ema_recorded_thesis_stream"], "*"),
           ("conf_ema, reset per video", ref["conf_ema_per_video_reset"], "P")]
    for lab, d, mk in pts:
        ax.scatter([d[x]], [d["quality"]], marker=mk, s=110 if mk == "*" else 50, color="k", zorder=5)
        ax.annotate(lab, (d[x], d["quality"]), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlabel("projected energy per frame, J (Jetson Nano)" if x == "energy_j" else "accurate-model usage")
    ax.set_ylabel(quality_label)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coverage(summary: pd.DataFrame, title: str, path, delta: float = 0.05):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    eps_labels = [f"{e:g}" for e in EPS_GRID]
    spec = [(("ltt", "lr_conf"), "#d62728", "o", "-", 9, "LTT (guarantee)"),
            (("crc", "lr_conf"), "#1f77b4", "s", "--", 6, "CRC (expectation guarantee)"),
            (("plugin", "lr_conf"), "#2ca02c", "^", "-", 6, "plug-in (no guarantee)"),
            (("ltt_frame_units", "lr_conf"), "#ff7f0e", "v", "-", 6, "LTT, frames as units (wrong)")]
    for (m, s), c, mk, ls, ms, lab in spec:
        g = summary[(summary.method == m) & (summary.scorer == s)].set_index("eps_label").reindex(eps_labels)
        ax.plot(EPS_GRID, g.covered, marker=mk, ls=ls, ms=ms, color=c, label=lab, mfc="none" if mk == "o" else c)
    ax.axhline(1 - delta, color="k", ls="--", lw=1, label=f"1 - delta = {1 - delta:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("target risk epsilon (mean quality loss per video)")
    ax.set_ylabel("share of splits with test risk <= epsilon")
    ax.text(0.02, 0.03, "score: lr_conf. LTT certifies no threshold and escalates every frame; CRC does the same whenever\n"
            "epsilon < 1/(n_cal + 1). Their coverage of 1.0 is therefore trivial.",
            transform=ax.transAxes, fontsize=7)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def paired_deltas(res: pd.DataFrame) -> pd.DataFrame:
    """Per split: method minus conf_ema on the same test videos, at the conf_ema-matched target."""
    cost = "energy_j" if "energy_j" in res.columns and res.energy_j.notna().any() else "usage"
    ce = res[res.method == "conf_ema"].set_index("split")[[cost, "quality", "risk_video"]]
    sel = res[res.eps_label.isin(["conf_ema_cal", "-"]) & (res.method != "conf_ema")]
    rows = []
    for (m, s), g in sel.groupby(["method", "scorer"]):
        g = g.set_index("split")
        d = g[[cost, "quality", "risk_video"]] - ce.loc[g.index]
        rows.append({"method": m, "scorer": s, "cost": cost,
                     "d_cost_mean": d[cost].mean(), "d_cost_lo": d[cost].quantile(0.025),
                     "d_cost_hi": d[cost].quantile(0.975),
                     "d_quality_mean": d.quality.mean(), "d_quality_lo": d.quality.quantile(0.025),
                     "d_quality_hi": d.quality.quantile(0.975),
                     "share_cheaper_and_not_worse": float(((d[cost] <= 0) & (d.quality >= 0)).mean())})
    return pd.DataFrame(rows)


def plot_paired(deltas: pd.DataFrame, title: str, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keep_scorers = {"-", "low_conf", "lr_conf"}
    show = deltas[deltas.method.isin(["plugin", "ltt", "rank@conf_ema_usage", "oracle@conf_ema_usage",
                                      "random@conf_ema_usage", "fast_only", "accurate_only", "conf_ema_reset"])
                  & deltas.scorer.isin(keep_scorers)]
    show = show[~((show.method == "ltt") & (show.scorer == "low_conf"))]  # identical to ltt:lr_conf
    fig, ax = plt.subplots(figsize=(7.5, 5))
    cmap = {"plugin": "#2ca02c", "crc": "#1f77b4", "ltt": "#d62728", "rank@conf_ema_usage": "#9467bd",
            "oracle@conf_ema_usage": "#7f7f7f", "random@conf_ema_usage": "k", "fast_only": "k", "conf_ema_reset": "#ff7f0e",
            "accurate_only": "k"}
    marks = {"low_conf": "o", "conf_drop": "v", "lr_conf": "s", "lr_conf_texture": "^", "-": "x"}
    for _, r in show.iterrows():
        ax.errorbar(r.d_cost_mean, r.d_quality_mean,
                    xerr=[[r.d_cost_mean - r.d_cost_lo], [r.d_cost_hi - r.d_cost_mean]],
                    yerr=[[r.d_quality_mean - r.d_quality_lo], [r.d_quality_hi - r.d_quality_mean]],
                    fmt=marks.get(r.scorer, "o"), color=cmap.get(r.method, "k"), alpha=0.8, ms=6, lw=0.8,
                    capsize=2)
        lab = f"{r.method}:{r.scorer}" if r.scorer != "-" else r.method
        lab = lab.replace("@conf_ema_usage", "@same usage")
        off = {"ltt": (5, -12), "plugin": (5, 4 if r.scorer == "lr_conf" else -12)}.get(r.method, (5, 4))
        ax.annotate(lab, (r.d_cost_mean, r.d_quality_mean), fontsize=7, xytext=off, textcoords="offset points")
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(0, color="k", lw=0.8)
    unit = "J/frame" if deltas.cost.iloc[0] == "energy_j" else "accurate usage"
    ax.set_xlabel(f"cost minus conf_ema ({unit}); left = cheaper")
    ax.set_ylabel("quality minus conf_ema; up = better")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
