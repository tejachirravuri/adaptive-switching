"""Run the calibrated-threshold study on one dataset and write everything to results/<dataset>/.

Usage:
    python scripts/run_study.py --dataset anti_uav_yolov8 --splits 500
    python scripts/run_study.py --dataset insulators --splits 300
Set DMS_THESIS_ROOT if the thesis folder is not at the default path.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from adaptive_switching import data, report, study

SPLIT_SIZES = {"anti_uav_yolov8": (22, 22), "anti_uav_yolo26": (22, 22), "insulators": (4, 5)}
QUALITY_LABEL = {"anti_uav_yolov8": "macro F1 vs human labels", "anti_uav_yolo26": "macro F1 vs human labels",
                 "insulators": "1 - miss rate vs accurate model"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(SPLIT_SIZES))
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="data_cache")
    args = ap.parse_args()

    out = Path(args.out) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    P = study.prepare(data.load(args.dataset, cache_dir=args.cache))
    ref = study.full_data_reference(P)
    print(f"{args.dataset}: {ref['n_frames']} frames, {ref['n_videos']} videos", flush=True)

    n_train, n_cal = SPLIT_SIZES[args.dataset]
    res = study.run_study(P, args.splits, n_train, n_cal, seed=args.seed, delta=args.delta)
    res.to_csv(out / "splits.csv.gz", index=False, float_format="%.6g")
    summary = study.summarize(res, args.delta)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.6g")

    crit = report.check_criteria(summary, res, args.delta)
    curves = report.all_curves(P)
    curves.to_csv(out / "tradeoff_curves.csv", index=False, float_format="%.6g")
    sizes = report.sample_size_table(delta=args.delta)
    sizes.to_csv(out / "sample_size.csv", index=False)

    meta = {"dataset": args.dataset, "splits": args.splits, "seed": args.seed, "delta": args.delta,
            "split_sizes_train_cal_test": [n_train, n_cal, ref["n_videos"] - n_train - n_cal],
            "runtime_s": round(time.time() - t0, 1)}
    (out / "reference.json").write_text(json.dumps({"meta": meta, "full_data": ref}, indent=2))
    (out / "criteria.json").write_text(json.dumps(crit, indent=2))

    title = f"{args.dataset}: energy vs quality ({ref['n_videos']} videos, {args.splits} splits)"
    report.plot_tradeoff(curves, ref, title, out / "fig_tradeoff.png", QUALITY_LABEL[args.dataset])
    report.plot_coverage(summary, f"{args.dataset}: does the risk guarantee hold on unseen videos?",
                         out / "fig_coverage.png", args.delta)
    deltas = report.paired_deltas(res)
    deltas.to_csv(out / "paired_vs_conf_ema.csv", index=False, float_format="%.6g")
    report.plot_paired(deltas, f"{args.dataset}: paired difference to conf_ema on the same test videos "
                       "(mean, 2.5-97.5% over splits)", out / "fig_paired_vs_conf_ema.png")
    print(json.dumps({k: v for k, v in crit.items() if k != "secondary_at_conf_ema_target"}, indent=2))
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
