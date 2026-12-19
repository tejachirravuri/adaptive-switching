"""Figures for Stage B2 from the saved run files."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

B2 = Path("results/b2")
EX = Path("results/exploratory")


def per_stream_insulators():
    r = pd.read_csv(B2 / "insulators/runs.csv.gz")
    on = r[(r.method == "online_risk") & (r.scorer == "low_conf") & (r.q == 0.05) & (r.gamma == 0.002) &
           (r.eps_label == "conf_ema_offline")].groupby("stream").agg(loss=("loss", "mean"), lo=("loss", "min"),
                                                                      hi=("loss", "max"), eps=("eps", "first"),
                                                                      T=("T", "first"), E=("energy_j", "mean"))
    get = lambda m, extra=None: r[(r.method == m) & ((r.scorer == "low_conf") | (r.scorer == "-")) &
                                  (r.eps_label.isin(["-", "conf_ema_offline"]))].set_index("stream")
    ce, fx, fo = get("conf_ema"), get("plugin_fixed"), get("fast_only")
    order = fo.loss.sort_values().index
    x = np.arange(len(order))
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    ax = axes[0]
    ax.plot(x, on.loc[order, "eps"], "k_", ms=18, mew=2, label="target epsilon (conf_ema's loss on the other 13 videos)")
    ax.scatter(x - 0.2, ce.loc[order, "loss"], marker="*", s=70, color="k", label="conf_ema (thesis)")
    ax.scatter(x, fx.loc[order, "loss"], marker="s", color="#2ca02c", label="fixed plug-in threshold")
    ax.errorbar(x + 0.2, on.loc[order, "loss"],
                yerr=[on.loc[order, "loss"] - on.loc[order, "lo"], on.loc[order, "hi"] - on.loc[order, "loss"]],
                fmt="o", color="#d62728", capsize=2, label="online risk controller (mean, min-max of 20 seeds)")
    ax.set_ylabel("realised miss rate on the video")
    ax.set_title("Insulator videos, one stream each (leave one video out); videos sorted by fast-only miss rate",
                 fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.scatter(x - 0.2, ce.loc[order, "energy_j"], marker="*", s=70, color="k")
    ax.scatter(x, fx.loc[order, "energy_j"], marker="s", color="#2ca02c")
    ax.scatter(x + 0.2, on.loc[order, "E"], marker="o", color="#d62728")
    ax.set_ylabel("projected J/frame")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(on.loc[s, 'T'])}" for s in order], rotation=45, fontsize=7)
    ax.set_xlabel("video length (frames)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(B2 / "insulators/fig_per_video.png", dpi=150)
    plt.close(fig)


def budget_tracking():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
    for ax, d in zip(axes, ["anti_uav_yolov8", "anti_uav_yolo26", "insulators"]):
        r = pd.read_csv(EX / d / "e2_budget_runs.csv.gz")
        for m, c, off in [("budget_fixed", "#2ca02c", -0.004), ("budget_online", "#d62728", 0.004)]:
            g = r[r.method == m]
            ax.scatter(g.budget + 2 * off, g.usage, s=6, alpha=0.3, color=c,
                       label=m.replace("budget_", "") + " threshold")
        b = np.array([0, 0.55])
        ax.plot(b, b, "k--", lw=0.8)
        ax.set_title(d, fontsize=9)
        ax.set_xlabel("usage budget u*")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("realised accurate usage per stream")
    axes[0].legend(fontsize=7, markerscale=3)
    fig.suptitle("Energy-budget control on unseen videos (exploratory budget sweep)", fontsize=10)
    fig.tight_layout()
    fig.savefig(B2 / "fig_budget_tracking.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    per_stream_insulators()
    budget_tracking()
    print("ok")
