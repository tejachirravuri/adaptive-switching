"""Stage B2: online risk controller and energy-budget controller on streams of unseen videos.

    python scripts/run_online.py --dataset insulators
    python scripts/run_online.py --dataset anti_uav_yolov8 --reps 200
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from adaptive_switching import data, online_study, study


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["anti_uav_yolov8", "anti_uav_yolo26", "insulators"])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/b2")
    ap.add_argument("--cache", default="data_cache")
    args = ap.parse_args()
    t0 = time.time()
    P = study.prepare(data.load(args.dataset, cache_dir=args.cache))
    ins = args.dataset == "insulators"
    kind = "leave_one_out" if ins else "half_concat"
    seeds = args.seeds if args.seeds is not None else (20 if ins else 1)
    eps_grid = online_study.EPS_GRID["insulators" if ins else "anti_uav"]
    res = online_study.run_online_study(P, kind, args.reps, eps_grid, seeds, args.seed)
    out = Path(args.out) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "runs.csv.gz", index=False, float_format="%.6g")
    summ = online_study.summarize_b2(res)
    summ.to_csv(out / "summary.csv", index=False, float_format="%.6g")
    crit = online_study.check_b2(res)
    crit["meta"] = {"dataset": args.dataset, "stream_kind": kind, "reps": args.reps if not ins else len(P.videos),
                    "probe_seeds": seeds, "seed": args.seed, "runtime_s": round(time.time() - t0, 1)}
    (out / "criteria.json").write_text(json.dumps(crit, indent=2))
    print(json.dumps(crit, indent=2))


if __name__ == "__main__":
    main()
