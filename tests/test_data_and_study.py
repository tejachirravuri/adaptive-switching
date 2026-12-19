from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_switching import data, study
from adaptive_switching.conf_ema import ConfEmaParams, ema_signals, replay
from adaptive_switching.energy import DETECTOR_ENERGY_J, cascade_energy_for


def test_sequence_id_parsing():
    assert data.sequence_id("val_20190925_101846_1_4_000120.jpg") == ("val_20190925_101846_1_4", 120)
    with pytest.raises(ValueError):
        data.sequence_id("no_frame_number.jpg")


def test_recover_fast_conf_round_trip():
    rng = np.random.default_rng(0)
    conf = rng.random(200)
    n_count = np.ones(200, int)
    conf[[5, 50]] = 0.0
    n_count[[5, 50]] = 0
    fe, se, _ = ema_signals(conf)
    rec = data.recover_fast_conf(fe, se, n_count)
    assert np.allclose(rec[:-1], conf[:-1], atol=1e-9)


def test_recover_fast_conf_detects_wrong_betas():
    conf = np.random.default_rng(1).random(50)
    fe, se, _ = ema_signals(conf, ConfEmaParams(fast_beta=0.5))
    with pytest.raises(ValueError):
        data.recover_fast_conf(fe, se, np.ones(50, int))


def test_cascade_energy():
    e = cascade_energy_for(np.array(["anti_uav"] * 4))
    esc = np.array([0, 1, 0, 1])
    fast, acc = DETECTOR_ENERGY_J["anti_uav"]["fast"], DETECTOR_ENERGY_J["anti_uav"]["accurate"]
    assert np.isclose(e.mean(esc), fast + 0.5 * acc)
    assert cascade_energy_for(np.array(["unknown"])) is None


def synthetic(n_videos=12, n_frames=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_videos):
        conf = np.clip(0.8 + 0.1 * rng.standard_normal(n_frames), 0, 1)
        hard = rng.random(n_frames) < 0.1
        conf[hard] = rng.random(hard.sum()) * 0.3
        q_fast = np.where(hard, 0.0, 1.0)
        d = pd.DataFrame({"dataset": "synthetic", "domain": "anti_uav", "video": f"v{v:02d}",
                          "pos": np.arange(n_frames), "fast_conf": conf, "n_count": (conf > 0).astype(int),
                          "q_fast": q_fast, "q_acc": 1.0, "gain": 1.0 - q_fast, "agree_fast": np.nan,
                          "rec_conf_ema": 0})
        for c in data.TEXTURE:
            d[c] = rng.random(n_frames)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def test_split_is_disjoint_by_video_and_run_split_produces_all_methods():
    P = study.prepare(synthetic())
    tr, ca, te = study.split_videos(len(P.videos), 4, 4, np.random.default_rng(0))
    assert not (set(tr) & set(ca)) and not (set(ca) & set(te)) and not (set(tr) & set(te))
    rows = pd.DataFrame(study.run_split(P, 0, 4, 4, seed=1))
    for m in ["fast_only", "accurate_only", "conf_ema", "conf_ema_reset", "random@conf_ema_usage", "oracle@conf_ema_usage",
              "rank@conf_ema_usage", "plugin", "crc", "ltt", "ltt_frame_units"]:
        assert m in set(rows.method), m
    assert rows.loc[rows.method == "accurate_only", "risk_video"].iloc[0] == 0
    # informative score: low confidence finds the hard frames, beats random at the same usage
    rank = rows[(rows.method == "rank@conf_ema_usage") & (rows.scorer == "low_conf")].risk_frame.iloc[0]
    rnd = rows[rows.method == "random@conf_ema_usage"].risk_frame.iloc[0]
    assert rank <= rnd


def test_video_mean_weights_videos_equally():
    x = np.array([1.0, 1.0, 1.0, 0.0])
    v = np.array([0, 0, 0, 1])
    assert study.video_mean(x, v) == 0.5


ROOT = data.DEFAULT_ROOT


@pytest.mark.skipif(not (Path(ROOT) / data.ANTI_UAV_RUNS["yolov8"]).exists(), reason="thesis data not present")
def test_conf_ema_reimplementation_reproduces_thesis_anti_uav_run():
    df = data.load_anti_uav("yolov8")
    assert df.video.nunique() == 67 and len(df) == 6208
    st = df.sort_values("image_idx")
    ch = replay(st.fast_conf.values, frame_idx=st.image_idx.values)
    assert (ch == st.rec_conf_ema.values.astype(bool)).all()
