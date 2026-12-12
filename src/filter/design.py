"""IIR filter design and *causal* streaming filtering.

Real-time paths use `OnlineFilter` (sosfilt with carried state): output at time t
depends only on samples <= t. Zero-phase `offline_filter` (forward-backward) uses
future samples and is restricted to offline analysis / training-set preparation
where the same causal filter would give equivalent band content.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps


def design_bandpass(fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    nyq = fs / 2
    if not (0 < lo < hi < nyq):
        raise ValueError(f"invalid band {lo}-{hi} Hz for fs={fs}")
    return sps.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


def design_highpass(fs: float, fc: float, order: int = 2) -> np.ndarray:
    return sps.butter(order, fc, btype="highpass", fs=fs, output="sos")


def design_lowpass(fs: float, fc: float, order: int = 4) -> np.ndarray:
    return sps.butter(order, fc, btype="lowpass", fs=fs, output="sos")


def design_notch(fs: float, f0: float, q: float = 30.0) -> np.ndarray | None:
    """IIR notch; returns None when f0 is at/above Nyquist (nothing to remove)."""
    if f0 >= fs / 2 * 0.98:
        return None
    b, a = sps.iirnotch(f0, q, fs=fs)
    return sps.tf2sos(b, a)


def chain(*sos: np.ndarray | None) -> np.ndarray:
    parts = [s for s in sos if s is not None]
    return np.vstack(parts) if parts else np.array([[1, 0, 0, 1, 0, 0]], dtype=float)


@dataclass
class OnlineFilter:
    """Causal multichannel SOS filter with persistent state."""

    sos: np.ndarray
    n_channels: int
    settle_samples: int = 0

    def __post_init__(self):
        self.sos = np.atleast_2d(np.asarray(self.sos, dtype=float))
        self._zi: np.ndarray | None = None
        self.samples_seen = 0

    def reset(self) -> None:
        self._zi = None
        self.samples_seen = 0

    @property
    def settled(self) -> bool:
        return self.samples_seen >= self.settle_samples

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[0] != self.n_channels:
            raise ValueError(f"expected ({self.n_channels}, n) input, got {x.shape}")
        if x.shape[1] == 0:
            return x.copy()
        # NaNs would poison the IIR state forever: filter with zeros, restore NaN markers
        nan = ~np.isfinite(x)
        xin = np.where(nan, 0.0, x)
        if self._zi is None:
            zi0 = sps.sosfilt_zi(self.sos)                  # (n_sections, 2)
            # (n_sections, n_channels, 2): steady state for a step at the first sample
            self._zi = zi0[:, None, :] * xin[None, :, 0:1]
        y, self._zi = sps.sosfilt(self.sos, xin, axis=1, zi=self._zi)
        y[nan] = np.nan
        self.samples_seen += x.shape[1]
        return y


def offline_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Zero-phase filter. NOT causal — offline analysis only."""
    return sps.sosfiltfilt(sos, x, axis=-1)


def causal_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Causal filter of a whole array (same response as OnlineFilter, incl. start-up)."""
    zi = sps.sosfilt_zi(sos)
    shape = (sos.shape[0],) + x.shape[:-1] + (2,)
    zi_full = np.broadcast_to(zi.reshape((sos.shape[0],) + (1,) * (x.ndim - 1) + (2,)), shape) \
        * x[..., 0][None, ..., None]
    y, _ = sps.sosfilt(sos, x, axis=-1, zi=zi_full)
    return y


def mi_filter_bank(fs: float, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(broad, mi) SOS chains: broad = HP 1 Hz (+notch) for quality, mi = band-pass + notch."""
    notches = [design_notch(fs, f, cfg.get("notch_q", 30.0)) for f in cfg.get("notch", [50.0, 60.0])]
    lo, hi = cfg.get("bandpass", [8.0, 30.0])
    broad = chain(design_highpass(fs, 1.0), *notches)
    mi = chain(design_bandpass(fs, lo, hi, cfg.get("bandpass_order", 4)), *notches)
    return broad, mi
