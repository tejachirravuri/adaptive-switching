import numpy as np
import pytest

from adaptive_switching.risk import (crc_index, hb_pvalue, ltt_index, min_units_for, plugin_index,
                                     pooled_risk_curve, threshold_grid, unit_loss_curves)


def brute_curves(s, g, u, T):
    out = []
    for v in np.unique(u):
        m = u == v
        out.append([(g[m] * (s[m] < t)).mean() for t in T])
    return np.array(out)


def test_unit_loss_curves_match_brute_force_and_are_monotone():
    rng = np.random.default_rng(0)
    s = rng.random(300).round(2)  # ties on purpose
    g = rng.random(300) * (rng.random(300) < 0.2)
    u = rng.integers(0, 7, 300)
    T = threshold_grid(s, 50)
    fast, _ = unit_loss_curves(s, g, u, T)
    assert np.allclose(fast, brute_curves(s, g, u, T))
    assert np.all(np.diff(fast, axis=1) >= -1e-15)
    assert np.allclose(fast[:, 0], 0)  # t = -inf escalates everything
    assert np.allclose(pooled_risk_curve(s, g, T), [(g * (s < t)).mean() for t in T])


def test_hb_pvalue_basic_properties():
    assert hb_pvalue(0.2, 0.1, 50) == 1.0
    assert np.isclose(hb_pvalue(0.0, 0.1, 30), 0.9 ** 30)
    ps = [hb_pvalue(0.02, 0.1, n) for n in (20, 50, 100, 400)]
    assert ps[-1] < ps[0]
    assert hb_pvalue(0.01, 0.1, 400) < 1e-6


def test_rule_of_three_sample_size():
    # with zero empirical risk, n ~ ln(1/delta) / eps
    n = min_units_for(0.01, 0.0, 0.05)
    assert abs(n - np.log(20) / 0.01) < 0.02 * n


def test_calibrators_pick_expected_indices():
    risk = np.array([0.0, 0.01, 0.02, 0.05, 0.2])
    assert plugin_index(risk, 10, 0.03) == 2
    assert plugin_index(risk, 10, -1) == 0
    # CRC: (n R + 1) / (n + 1) <= eps
    assert crc_index(risk, 99, 0.03) == 2  # (99*0.02+1)/100 = 0.0298
    assert crc_index(risk, 9, 0.03) == 0  # B/(n+1) = 0.1 > eps -> escalate all
    assert ltt_index(risk, 5, 0.03) == 0  # too few units -> fallback


def test_ltt_stops_at_first_non_rejection():
    risk = np.array([0.0, 0.001, 0.5, 0.001])
    assert ltt_index(risk, 5000, 0.05) == 1


@pytest.mark.parametrize("calib", ["ltt", "crc"])
def test_guarantee_holds_on_synthetic_exchangeable_units(calib):
    """Units drawn i.i.d.: LTT must cover in >= 1-delta of trials, CRC in expectation."""
    rng = np.random.default_rng(1)
    eps, delta, n_cal, n_test = 0.1, 0.1, 200, 2000

    def draw(n):
        # unit-level loss curve: loss(t) = min(1, t * a) with random a, t on a grid
        a = rng.exponential(0.3, n)
        T = np.linspace(0, 1, 101)
        return np.minimum(1.0, a[:, None] * T[None, :])

    covered, test_risks = [], []
    for _ in range(300):
        cal, test = draw(n_cal), draw(n_test)
        r = cal.mean(0)
        idx = ltt_index(r, n_cal, eps, delta) if calib == "ltt" else crc_index(r, n_cal, eps)
        tr = test[:, idx].mean()
        covered.append(tr <= eps)
        test_risks.append(tr)
    if calib == "ltt":
        assert np.mean(covered) >= 1 - delta
    else:
        assert np.mean(test_risks) <= eps + 0.005
