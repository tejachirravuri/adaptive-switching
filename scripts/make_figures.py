"""Redraw all figures from the saved result files (no re-run needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from adaptive_switching import report

QUALITY_LABEL = {"anti_uav_yolov8": "macro F1 vs human labels", "anti_uav_yolo26": "macro F1 vs human labels",
                 "insulators": "1 - miss rate vs accurate model"}


def main(results="results"):
    for d in sorted(Path(results).iterdir()):
        if not (d / "summary.csv").exists():
            continue
        name = d.name
        ref = json.loads((d / "reference.json").read_text())
        meta, full = ref["meta"], ref["full_data"]
        summary = pd.read_csv(d / "summary.csv", keep_default_na=False, na_values=[""])
        curves = pd.read_csv(d / "tradeoff_curves.csv")
        deltas = pd.read_csv(d / "paired_vs_conf_ema.csv", keep_default_na=False, na_values=[""])
        report.plot_tradeoff(curves, full, f"{name}: energy vs quality ({full['n_videos']} videos, "
                             f"{meta['splits']} splits)", d / "fig_tradeoff.png", QUALITY_LABEL[name])
        report.plot_coverage(summary, f"{name}: does the risk guarantee hold on unseen videos?",
                             d / "fig_coverage.png", meta["delta"])
        report.plot_paired(deltas, f"{name}: paired difference to conf_ema, same test videos\n"
                           "(mean, 2.5-97.5% over splits; epsilon = conf_ema's calibration risk)",
                           d / "fig_paired_vs_conf_ema.png")
        print("figures ->", d)


if __name__ == "__main__":
    main(*sys.argv[1:])
