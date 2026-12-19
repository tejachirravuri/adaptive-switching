"""Per-frame energy model (projection from measured Jetson Nano numbers).

Source: thesis telemetry, Jetson Nano, TensorRT FP16, POM_5V_IN rail,
energy per inference = mean board input power / TensorRT throughput.
These are detector energies; the policy energies computed here are
projections (detector energy x how often each detector runs), not
measurements of a running policy.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# J per inference, measured (JETSON_POWER_TELEMETRY.md, 2026-05-08).
DETECTOR_ENERGY_J = {
    "anti_uav": {"fast": 0.313, "accurate": 3.270},
    "glass": {"fast": 0.329, "accurate": 3.318},
    "porcelain": {"fast": 0.331, "accurate": 3.298},
}

# Scene-proxy energy lower bound, as the thesis defines it: idle board input
# power times measured proxy time (no proxy-only power trace exists).
IDLE_POWER_W = 2.279
PROXY_TIME_ALL_STRUCTURAL_S = 17.6741e-3  # "all structural features measured", Jetson
PROXY_ENERGY_J = IDLE_POWER_W * PROXY_TIME_ALL_STRUCTURAL_S


@dataclass(frozen=True)
class CascadeEnergy:
    """Energy of a cascade: the fast model always runs, the accurate one on demand."""

    fast_j: np.ndarray  # per-frame fast-detector energy
    acc_j: np.ndarray  # per-frame accurate-detector energy

    def per_frame(self, escalate: np.ndarray, proxy: bool = False) -> np.ndarray:
        e = self.fast_j + np.asarray(escalate, dtype=float) * self.acc_j
        if proxy:
            e = e + PROXY_ENERGY_J
        return e

    def mean(self, escalate: np.ndarray, proxy: bool = False) -> float:
        return float(np.mean(self.per_frame(escalate, proxy)))

    def accurate_only(self) -> float:
        """Accurate model alone (no fast pass)."""
        return float(np.mean(self.acc_j))

    def fast_only(self) -> float:
        return float(np.mean(self.fast_j))


def cascade_energy_for(domains: np.ndarray) -> CascadeEnergy | None:
    """Per-frame detector energies from each frame's domain; None if unknown."""
    domains = np.asarray(domains)
    if not all(d in DETECTOR_ENERGY_J for d in np.unique(domains)):
        return None
    fast = np.array([DETECTOR_ENERGY_J[d]["fast"] for d in domains])
    acc = np.array([DETECTOR_ENERGY_J[d]["accurate"] for d in domains])
    return CascadeEnergy(fast, acc)
