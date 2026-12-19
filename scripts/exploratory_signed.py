"""E4 (exploratory): score the SIGNED benefit of escalating, not just "accurate helps".

Scores, all out-of-fold by video (GroupKFold, 5 folds):
  lr_help        P(accurate better)                                  (= lr_conf of Stage B)
  lr_help_harm   P(accurate better) - P(accurate worse)              (two classifiers)
  ridge_delta    linear regression on q_acc - q_fast
Quality at fixed accurate-usage levels on the whole dataset.

    python scripts/exploratory_signed.py --dataset anti_uav_yolo26
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adaptive_switching import data, study
from adaptive_switching.scores import CONF_FEATURES

USAGES = (0.02, 0.05, 0.1, 0.164, 0.2, 0.3, 0.5)


def oof(P, fit_predict):
    X = P.df[CONF_FEATURES].values
    out = np.empty(len(P.df))
    for tr, te in GroupKFold(5).split(X, groups=P.vcode):
        out[te] = fit_predict(X[tr], tr, X[te])
    return out


def clf(y):
    def f(Xtr, tr, Xte):
        yt = y[tr]
        if yt.min() == yt.max():
            return np.zeros(len(Xte))
        m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        return m.fit(Xtr, yt).predict_proba(Xte)[:, 1]
    return f


def quality_at(P, score, rng):
    res = {}
    for u in USAGES:
        esc = study.top_k(score, int(round(u * len(score))), rng)
        res[f"{u:g}"] = float(np.where(esc, P.q_acc, P.q_fast).mean())
        res[f"harm@{u:g}"] = int((esc & (P.q_acc < P.q_fast)).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    args = ap.parse_args()
    P = study.prepare(data.load(args.dataset, cache_dir="data_cache"))
    d = P.q_acc - P.q_fast
    help_, harm = (d > 0).astype(int), (d < 0).astype(int)
    p_help = oof(P, clf(help_))
    p_harm = oof(P, clf(harm)) if harm.sum() else np.zeros(len(d))
    ridge = oof(P, lambda Xtr, tr, Xte: make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xtr, d[tr]).predict(Xte))
    rng = np.random.default_rng(0)
    rows = [{"score": "low_conf", **quality_at(P, 1 - P.df.fast_conf.values, rng)},
            {"score": "lr_help", **quality_at(P, p_help, rng)},
            {"score": "lr_help_minus_harm", **quality_at(P, p_help - p_harm, rng)},
            {"score": "ridge_delta", **quality_at(P, ridge, rng)},
            {"score": "oracle_signed", **quality_at(P, d, rng)}]
    t = pd.DataFrame(rows)
    out = Path("results/exploratory") / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "e4_signed_benefit.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(f"frames accurate better {help_.sum()}, worse {harm.sum()}")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
