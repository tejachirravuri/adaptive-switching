import numpy as np

from adaptive_switching.conf_ema import ConfEmaParams, ema_signals, replay


def test_ema_uses_previous_frame_confidence():
    conf = np.array([0.8, 0.2, 0.2, 0.2])
    fe, se, drop = ema_signals(conf, ConfEmaParams())
    # frame 0 sees the initial 0; frame 1 sees conf[0]=0.8
    assert fe[0] == 0.0 and se[0] == 0.0
    assert np.isclose(fe[1], 0.3 * 0.8)
    assert np.isclose(se[1], 0.02 * 0.8)
    assert np.all(drop >= 0)


def test_no_switch_during_warmup_and_switch_after_confidence_drop():
    p = ConfEmaParams(warmup=5, min_dwell=1, max_switches_per_100=100)
    conf = np.r_[np.full(60, 0.8), np.full(20, 0.1)]
    ch = replay(conf, p)
    assert not ch[:5].any()
    assert not ch[:60].any()  # steady confidence -> no drop -> fast only
    assert ch[61:70].any()  # confidence collapsed -> escalate


def test_hysteresis_holds_state_inside_band():
    p = ConfEmaParams(c_low=0.1, c_high=0.5, warmup=0, min_dwell=1, max_switches_per_100=100)
    # drive the drop up, then back into the band: state must stay 's'
    conf = np.r_[np.full(80, 0.9), np.full(3, 0.0), np.full(2, 0.6)]
    _, _, drop = ema_signals(conf, p)
    ch = replay(conf, p)
    j = np.argmax(drop >= 0.5)
    assert ch[j]
    band = (drop > 0.1) & (drop < 0.5) & (np.arange(len(drop)) > j)
    assert ch[band].all()


def test_min_dwell_blocks_fast_switch_back():
    p = ConfEmaParams(c_low=0.05, c_high=0.2, warmup=0, min_dwell=10, max_switches_per_100=100)
    conf = np.r_[np.full(80, 0.9), np.zeros(3), np.full(30, 0.9)]
    _, _, drop = ema_signals(conf, p)
    ch = replay(conf, p)
    assert ch.any()
    first = np.argmax(ch)
    assert drop[first + 5] <= p.c_low  # hysteresis alone would switch back here ...
    assert ch[first:first + 10].all()  # ... but the stabiliser holds for min_dwell frames
    assert not ch[first + 10:].any()
