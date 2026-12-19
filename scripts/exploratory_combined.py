"""E5 (exploratory): online risk controller under an energy cap.

Escalate iff u >= max(tau_risk, tau_cap).
  tau_risk: risk controller with probing (as in B2, warm start from offline plug-in).
  tau_cap : usage tracker, tau_cap <- clip(tau_cap + gamma_u * (1[escalated] - cap), 0, 1).
            Clipping at 0 keeps it from drifting down while the risk side is the binding one.
Probes count against the cap's energy but are not escalations of the rule.

    python scripts/exploratory_combined.py --dataset insulators
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_switching import data, online_study, study
from adaptive_switching.online import QuantileMap, plugin_tau


def combined(u, g, eps, q, gamma, tau0, cap, gamma_u, coins):
    u, g, coins = (np.asarray(x, float).tolist() for x in (u, g, coins))
    T = len(u)
    esc, probe = [False] * T, [False] * T
    tr, tc = float(tau0), 1.0 - cap
    for t in range(T):
        e = u[t] >= max(tr, tc)
        l = 0.0
        if e:
            esc[t] = True
        elif coins[t] < q:
            probe[t] = True
            l = g[t] / q
        tr += gamma * (eps - l)
        tc = min(1.0, max(0.0, tc + gamma_u * ((1.0 if e else 0.0) - cap)))
    return np.array(esc), np.array(probe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=None)
    args = ap.parse_args()
    P = study.prepare(data.load(args.dataset, cache_dir="data_cache"))
    ins = args.dataset == "insulators"
    seeds = args.seeds or (20 if ins else 1)
    kind = "leave_one_out" if ins else "half_concat"
    rows = []
    for sid, off, idx in online_study.make_streams(P, kind, args.reps, 2026):
        s_off, s_str = 1 - P.df.fast_conf.values[off], 1 - P.df.fast_conf.values[idx]
        qm = QuantileMap(s_off)
        u_off, u_s = qm(s_off), qm(s_str)
        eps = float((P.gain[off] * ~P.conf_ema[off]).mean())
        cap0 = float(P.conf_ema[off].mean())
        tau1 = plugin_tau(u_off, P.gain[off], eps)
        rows.append({"stream": sid, "method": "conf_ema", "eps": eps,
                     **online_study.stream_metrics(P, idx, P.conf_ema[idx])})
        for capm in (1.0, 1.5, 2.0):
            cap = min(1.0, cap0 * capm)
            for k in range(seeds):
                coins = np.random.default_rng([2026, int(sid), k]).random(len(idx))
                esc, probe = combined(u_s, P.gain[idx], eps, 0.05, 0.002, tau1, cap, 0.01, coins)
                rows.append({"stream": sid, "method": f"risk_under_cap x{capm:g}", "eps": eps, "cap": cap, "seed": k,
                             **online_study.stream_metrics(P, idx, esc | probe)})
    r = pd.DataFrame(rows)
    r["met_eps"] = (r.loss <= r.eps + 1e-12).astype(float)
    r["usage_over_cap_rel"] = (r.usage - r.cap) / r.cap
    agg = r.groupby("method").agg(loss=("loss", "mean"), eps=("eps", "mean"), met_eps=("met_eps", "mean"),
                                  usage=("usage", "mean"), quality=("quality", "mean"),
                                  max_usage_over_cap=("usage_over_cap_rel", "max"),
                                  **({"energy_j": ("energy_j", "mean")} if "energy_j" in r else {})).reset_index()
    out = Path("results/exploratory") / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / "e5_risk_under_cap.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 200)
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
