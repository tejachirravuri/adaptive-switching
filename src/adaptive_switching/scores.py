"""Escalation scores: higher = more reason to run the accurate model on this frame."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .conf_ema import ConfEmaParams, ema_signals
from .data import TEXTURE

CONF_FEATURES = ["fast_conf", "no_det", "n_count_c", "d_conf", "fast_ema", "slow_ema", "conf_drop"]
TEXTURE_FEATURES = ["log_L", "H", "color_entropy", "log_tenengrad", "edge_density",
                    "local_contrast", "bright_fraction", "hue_std", "brightness_mean"]


def add_features(df: pd.DataFrame, p: ConfEmaParams = ConfEmaParams()) -> pd.DataFrame:
    """Per-video (reset at each video start) confidence features + texture transforms."""
    df = df.copy()
    parts = {"fast_ema": [], "slow_ema": [], "conf_drop": [], "d_conf": []}
    for _, g in df.groupby("video", sort=False):
        c = g.fast_conf.values
        fe, se, drop = ema_signals(c, p)
        parts["fast_ema"].append(pd.Series(fe, index=g.index))
        parts["slow_ema"].append(pd.Series(se, index=g.index))
        parts["conf_drop"].append(pd.Series(drop, index=g.index))
        parts["d_conf"].append(pd.Series(np.diff(c, prepend=c[0]) if len(c) else c, index=g.index))
    for k, v in parts.items():
        df[k] = pd.concat(v).reindex(df.index)
    df["no_det"] = (df.n_count == 0).astype(float)
    df["n_count_c"] = np.minimum(df.n_count, 5).astype(float)
    df["log_L"] = np.log1p(df.L.clip(lower=0))
    df["log_tenengrad"] = np.log1p(df.tenengrad.clip(lower=0))
    for c in TEXTURE:
        if df[c].isna().any():
            df[c] = df[c].fillna(df[c].median())
    return df


class Scorer:
    name: str = ""
    uses_texture: bool = False
    needs_training: bool = False

    def fit(self, train: pd.DataFrame) -> "Scorer":
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


class LowConfidence(Scorer):
    """Current frame: 1 - fast mean confidence (the fast model already ran on it)."""

    name = "low_conf"

    def score(self, df):
        return 1.0 - df.fast_conf.values


class ConfDrop(Scorer):
    """Thesis signal (lagged EMA drop), thresholded without hysteresis or dwell."""

    name = "conf_drop"

    def score(self, df):
        return df.conf_drop.values


class Logistic(Scorer):
    needs_training = True

    def __init__(self, features: list[str], name: str, uses_texture: bool = False, C: float = 1.0):
        self.features, self.name, self.uses_texture, self.C = features, name, uses_texture, C
        self.model = None
        self.constant = None

    def fit(self, train):
        y = (train.gain.values > 0).astype(int)
        if y.min() == y.max():  # no positive frame in the training videos
            self.constant = float(y[0])
            return self
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, class_weight="balanced",
                                                                         max_iter=2000))
        self.model.fit(train[self.features].values, y)
        return self

    def score(self, df):
        if self.model is None:
            return np.full(len(df), self.constant if self.constant is not None else 0.0)
        return self.model.decision_function(df[self.features].values)


def make_scorers() -> list[Scorer]:
    return [
        LowConfidence(),
        ConfDrop(),
        Logistic(CONF_FEATURES, "lr_conf"),
        Logistic(CONF_FEATURES + TEXTURE_FEATURES, "lr_conf_texture", uses_texture=True),
    ]
