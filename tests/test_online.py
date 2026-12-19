import numpy as np

from adaptive_switching import online_study, study
from adaptive_switching.online import (QuantileMap, budget_controller, plugin_tau, risk_bound,
                                       risk_controller)
from test_data_and_study import synthetic


def test_quantile_map():
    qm = QuantileMap(np.array([0.1, 0.2, 0.3, 0.4]))
    assert np.allclose(qm(np.array([0.0, 0.2, 0.35, 1.0])), [0.0, 0.5, 0.75, 1.0])


def test_plugin_tau_is_largest_feasible():
    u = np.linspace(0.01, 1, 100)
    g = (u < 0.3).astype(float)  # loss lives in the low-score frames
    tau = plugin_tau(u, g, eps=0.1)
    assert np.mean(g * (u < tau)) <= 0.1
    assert np.mean(g * (u < tau + 0.02)) > 0.1


def test_risk_controller_bound_holds_on_adversarial_streams():
    rng = np.random.default_rng(0)
    for trial in range(30):
        T = int(rng.integers(200, 3000))
        u = rng.random(T)
        g = (rng.random(T) < rng.random()).astype(float)  # arbitrary loss rate, unrelated to u
        eps, q, gamma = 0.05, 0.1, 0.01
        tau0 = rng.random()
        esc, probe, lhat, taus = risk_controller(u, g, eps, q, gamma, tau0, rng.random(T))
        assert lhat.mean() <= risk_bound(eps, q, gamma, tau0, T) + 1e-12
        assert taus.min() >= -gamma / q - 1e-12
        assert not (esc & probe).any()


def test_risk_controller_tracks_target_on_long_stream():
    rng = np.random.default_rng(1)
    T = 200_000
    u = rng.random(T)
    g = (rng.random(T) < 0.5 * (1 - u)).astype(float)  # lower score -> more loss
    eps, q = 0.05, 0.1
    esc, probe, lhat, _ = risk_controller(u, g, eps, q, 0.002, 0.5, rng.random(T))
    realised = (g * ~(esc | probe)).mean()
    assert abs(lhat.mean() - eps) < 0.005
    assert realised <= eps


def test_budget_controller_hits_usage():
    rng = np.random.default_rng(2)
    u = np.clip(rng.random(20_000) + 0.3 * np.sin(np.arange(20_000) / 500), 0, 1)  # drifting scores
    esc = budget_controller(u, 0.2, 0.01, 0.8)
    assert abs(esc.mean() - 0.2) < 0.01


def test_online_stream_runs_and_bound_holds():
    P = study.prepare(synthetic(n_videos=8, n_frames=120))
    rows = []
    for sid, off, idx in online_study.make_streams(P, "half_concat", 3, 0):
        rows += online_study.run_stream(P, sid, off, idx, (0.05,), 2, 0)
    import pandas as pd
    r = pd.DataFrame(rows)
    on = r[r.method == "online_risk"]
    assert on.bound_ok.astype(bool).all()
    for m in ["conf_ema", "budget_online", "budget_fixed", "plugin_fixed", "online_risk_coldstart"]:
        assert m in set(r.method)
