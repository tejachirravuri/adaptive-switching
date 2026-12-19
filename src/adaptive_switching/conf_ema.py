"""Re-implementation of the thesis `conf_ema` policy (hand-tuned baseline).

Mirrors `dms/policies.py::ConfEMA` + `dms/controllers.py::{Hysteresis,
SwitchStabiliser}` from the thesis code. Frame k's decision uses the fast
model's mean confidence on frame k-1 (the thesis input contract).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConfEmaParams:
    fast_beta: float = 0.30
    slow_beta: float = 0.02
    c_low: float = 0.007  # value used in the thesis Anti-UAV and multi-video runs
    c_high: float = 0.02
    warmup: int = 5
    min_dwell: int = 10
    max_switches_per_100: int = 12


def ema_signals(fast_conf: np.ndarray, p: ConfEmaParams = ConfEmaParams(), initial_conf: float = 0.0):
    """fast_ema, slow_ema, conf_drop per frame (frame k sees conf of frame k-1)."""
    fast_conf = np.asarray(fast_conf, dtype=float)
    n = len(fast_conf)
    lagged = np.empty(n)
    if n:
        lagged[0] = initial_conf
        lagged[1:] = fast_conf[:-1]
    fe = np.empty(n)
    se = np.empty(n)
    f = s = None
    for k in range(n):
        c = lagged[k]
        if f is None:
            f = s = c
        else:
            f = p.fast_beta * c + (1 - p.fast_beta) * f
            s = p.slow_beta * c + (1 - p.slow_beta) * s
        fe[k] = f
        se[k] = s
    drop = np.maximum(0.0, (se - fe) / (se + 1e-9))
    return fe, se, drop


def replay(fast_conf: np.ndarray, p: ConfEmaParams = ConfEmaParams(), frame_idx: np.ndarray | None = None,
           initial_conf: float = 0.0) -> np.ndarray:
    """Return a boolean array: True where conf_ema runs the accurate model."""
    _, _, drop = ema_signals(fast_conf, p, initial_conf)
    n = len(drop)
    idx = np.arange(n) if frame_idx is None else np.asarray(frame_idx)
    out = np.zeros(n, dtype=bool)
    state = "n"  # hysteresis state
    last = None  # stabiliser state
    dwell = 0
    events: deque = deque()
    for k in range(n):
        fi = int(idx[k])
        if fi < p.warmup:
            req = "n"
        else:
            if state == "n" and drop[k] >= p.c_high:
                state = "s"
            elif state == "s" and drop[k] <= p.c_low:
                state = "n"
            req = state
        if last is None:
            last, dwell = req, 1
        else:
            while events and events[0] <= fi - 100:
                events.popleft()
            if req != last and (dwell < p.min_dwell or len(events) >= p.max_switches_per_100):
                req = last
            if req == last:
                dwell += 1
            else:
                events.append(fi)
                dwell = 1
                last = req
        out[k] = last == "s"
    return out
