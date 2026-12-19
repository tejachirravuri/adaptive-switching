"""Load the thesis' per-frame results into one canonical frame table.

Canonical columns (one row per frame, ordered by video then position):
    dataset, domain, video, pos           identity and order inside the video
    fast_conf                             fast-model mean confidence on this frame (0 if no box)
    n_count                               number of fast-model boxes (conf >= 0.25)
    q_fast, q_acc                         per-frame quality of each detector
    gain = max(0, q_acc - q_fast)         loss if the frame is NOT escalated
    agree_fast                            (insulators) fast output IoU-matches accurate output
    rec_conf_ema                          conf_ema's recorded choice in the thesis run (1 = accurate)
    texture columns (TEXTURE)             scene-proxy features computed by the thesis code

The thesis folder is only read, never written.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .conf_ema import ConfEmaParams

DEFAULT_ROOT = Path(os.environ.get("DMS_THESIS_ROOT", r"G:\Teja_Master_Thesis\dms_thesis"))
ANTI_UAV_RUNS = {
    "yolov8": "results/anti_uav_dms/anti_uav_yolov8_n_l_cuda_all/anti_uav_per_image.csv",
    "yolo26": "results/anti_uav_dms/anti_uav_yolo26_n_l_cuda_all/anti_uav_per_image.csv",
}
INSULATOR_DIR = "results/remote_pull/multi_video_full_gpu_cpu_nl_final"
TEXTURE = ["L", "H", "color_entropy", "tenengrad", "edge_density", "local_contrast",
           "bright_fraction", "hue_std", "brightness_mean"]
_SEQ_RE = re.compile(r"^(?P<seq>.+)_(?P<frame>\d+)\.(jpg|png)$")


def sequence_id(image_file: str) -> tuple[str, int]:
    """'val_20190925_101846_1_4_000120.jpg' -> ('val_20190925_101846_1_4', 120)."""
    m = _SEQ_RE.match(image_file)
    if not m:
        raise ValueError(f"cannot parse sequence id from {image_file!r}")
    return m.group("seq"), int(m.group("frame"))


def recover_fast_conf(fast_ema: np.ndarray, slow_ema: np.ndarray, n_count: np.ndarray,
                      p: ConfEmaParams = ConfEmaParams()) -> np.ndarray:
    """Invert the thesis EMA to get each frame's fast-model mean confidence.

    In the thesis stream, fast_ema[k] = b * conf[k-1] + (1 - b) * fast_ema[k-1], starting
    from conf[-1] = 0. So conf[k-1] = (fast_ema[k] - (1 - b) fast_ema[k-1]) / b. The slow
    EMA gives a second, independent inversion; both must agree.
    """
    fe, se = np.asarray(fast_ema, float), np.asarray(slow_ema, float)
    c_f = (fe[1:] - (1 - p.fast_beta) * fe[:-1]) / p.fast_beta
    c_s = (se[1:] - (1 - p.slow_beta) * se[:-1]) / p.slow_beta
    err = np.max(np.abs(c_f - c_s)) if len(c_f) else 0.0
    if err > 1e-6:
        raise ValueError(f"EMA inversion inconsistent (max err {err:.2e}); betas differ?")
    conf = np.empty(len(fe))
    conf[:-1] = c_f
    # The last frame's own confidence never entered an EMA. Known exactly if no box.
    conf[-1] = 0.0 if n_count[-1] == 0 else conf[-2]
    conf = np.clip(conf, 0.0, 1.0)
    conf[np.asarray(n_count) == 0] = 0.0
    return conf


def load_anti_uav(pair: str = "yolov8", root: Path = DEFAULT_ROOT) -> pd.DataFrame:
    path = Path(root) / ANTI_UAV_RUNS[pair]
    raw = pd.read_csv(path)
    ce = raw[raw.policy == "conf_ema"].sort_values("image_idx").reset_index(drop=True)
    assert ce.image_file.is_unique
    ids = ce.image_file.map(sequence_id)
    df = pd.DataFrame({
        "dataset": f"anti_uav_{pair}",
        # Jetson energy was measured for the YOLOv8 pair only; another domain label keeps
        # the YOLO26 run on accurate-usage cost instead of borrowing YOLOv8 energies.
        "domain": "anti_uav" if pair == "yolov8" else f"anti_uav_{pair}",
        "video": [s for s, _ in ids],
        "raw_frame": [f for _, f in ids],
        "image_idx": ce.image_idx.values,
    })
    df["fast_conf"] = recover_fast_conf(ce.fast_ema.values, ce.slow_ema.values, ce.n_count.values)
    df["n_count"] = ce.n_count.values
    df["q_fast"] = ce.n_gt_f1.values
    df["q_acc"] = ce.s_gt_f1.values
    df["gain"] = np.maximum(0.0, df.q_acc - df.q_fast)
    df["agree_fast"] = np.nan
    df["rec_conf_ema"] = ce.s_choice.values.astype(int)
    df["rec_fast_ema"] = ce.fast_ema.values
    df["rec_thresh"] = list(zip(ce.policy_thresh_low, ce.policy_thresh_high))
    for c in TEXTURE:
        df[c] = ce[c].values
    df = df.sort_values(["video", "raw_frame"], kind="stable").reset_index(drop=True)
    df["pos"] = df.groupby("video").cumcount()
    return df


def insulator_runs(root: Path = DEFAULT_ROOT, run_suffix: str = "yolov8_n_l_cuda") -> list[Path]:
    base = Path(root) / INSULATOR_DIR
    return sorted(p for p in base.glob(f"*/*/*_{run_suffix}") if (p / "frame_features.csv").exists())


def load_insulators(root: Path = DEFAULT_ROOT, run_suffix: str = "yolov8_n_l_cuda") -> pd.DataFrame:
    """14 insulator videos. Quality is agreement with the accurate model (no human labels).

    Video names are replaced by anonymous ids (glass_01, ...), so no source name leaves
    this function.
    """
    frames = []
    counters: dict[str, int] = {}
    for run in insulator_runs(root, run_suffix):
        ff = pd.read_csv(run / "frame_features.csv")
        domain = str(ff.domain.iloc[0])
        counters[domain] = counters.get(domain, 0) + 1
        vid = f"{domain}_{counters[domain]:02d}"
        sw = pd.read_csv(run / "sweep_per_frame.csv", usecols=["policy", "frame_idx", "s_choice", "iou_match"])
        rec = sw[sw.policy == "conf_ema"].set_index("frame_idx").s_choice
        agree = sw[sw.policy == "n_only"].set_index("frame_idx").iou_match
        ff = ff.sort_values("frame_idx").reset_index(drop=True)
        d = pd.DataFrame({
            "dataset": "insulators",
            "domain": domain,
            "video": vid,
            "raw_frame": ff.frame_idx.values,
            "image_idx": ff.frame_idx.values,
            "fast_conf": ff.n_mean_conf.values,
            "n_count": ff.n_count.values,
            "q_fast": 1.0 - ff.benefit_positive.values,
            "q_acc": 1.0,
            "gain": ff.benefit_positive.values.astype(float),
            "agree_fast": agree.reindex(ff.frame_idx).values.astype(float),
            "rec_conf_ema": rec.reindex(ff.frame_idx).values.astype(int),
            "rec_fast_ema": ff.fast_ema.values,
        })
        for c in TEXTURE:
            d[c] = ff[c].values
        d["pos"] = np.arange(len(d))
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def load(name: str, root: Path = DEFAULT_ROOT, cache_dir: Path | None = None) -> pd.DataFrame:
    """name in {'anti_uav_yolov8', 'anti_uav_yolo26', 'insulators'}; optional pickle cache."""
    if cache_dir is not None:
        cache = Path(cache_dir) / f"{name}.pkl"
        if cache.exists():
            return pd.read_pickle(cache)
    if name.startswith("anti_uav_"):
        df = load_anti_uav(name.removeprefix("anti_uav_"), root)
    elif name == "insulators":
        df = load_insulators(root)
    else:
        raise KeyError(name)
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        df.to_pickle(Path(cache_dir) / f"{name}.pkl")
    return df
