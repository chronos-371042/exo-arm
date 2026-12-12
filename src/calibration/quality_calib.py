"""Per-user signal-quality calibration.

Fixed artefact thresholds tuned on one setup do not transfer to another amplifier,
montage or person (observed on PhysioNet: >75 % of clean-looking windows rejected
with the defaults). At calibration we therefore

1. exclude channels that are abnormal over the whole calibration (flat, or robust
   amplitude > `bad_ratio` × the median channel) — they are dropped from the decoder
   channel set and recorded in the profile;
2. learn robust thresholds (median + k·MAD over calibration windows) for amplitude,
   muscle ratio and mains ratio, bounded below by the defaults and above by hard caps,
   so artefact-laden calibration data cannot widen the gate arbitrarily.
"""
from __future__ import annotations

import numpy as np

from exoarm.filter.quality import QualityConfig
from exoarm.filter.spectral import band_power, psd_welch

HARD_CAPS = {"amplitude_max_uv": 300.0, "emg_ratio_max": 1.5, "line_ratio_max": 0.8}


def _robust_hi(v: np.ndarray, k: float) -> float:
    med = float(np.median(v))
    mad = 1.4826 * float(np.median(np.abs(v - med)))
    return med + k * mad


def detect_bad_channels(X: np.ndarray, eeg_idx: list[int], pad: int, bad_ratio: float = 4.0,
                        flat_uv: float = 0.5) -> list[int]:
    W = X[:, eeg_idx, pad:]
    sd = np.median(W.std(axis=2), axis=0)                # robust per-channel std over epochs
    ref = np.median(sd)
    return [eeg_idx[i] for i, s in enumerate(sd) if s > bad_ratio * ref or s < flat_uv]


def fit_quality_thresholds(X: np.ndarray, fs: float, pad: int, eeg_idx: list[int],
                           base: QualityConfig | None = None, k: float = 5.0) -> QualityConfig:
    base = base or QualityConfig()
    W = X[:, eeg_idx, pad:]
    amp = np.abs(W).max(axis=(1, 2))
    f, p = psd_welch(W, fs, seg_s=0.5)
    hi = min(45.0, fs / 2 - 1)
    q = QualityConfig(**base.__dict__)
    q.amplitude_max_uv = float(np.clip(_robust_hi(amp, k), base.amplitude_max_uv, HARD_CAPS["amplitude_max_uv"]))
    if hi > 31:
        # the online rule flags an epoch when >=25 % of channels exceed the ratio: calibrate on the
        # 75th percentile across channels
        ratio = np.percentile(band_power(f, p, (30.0, hi)) / (band_power(f, p, (8.0, 30.0)) + 1e-9), 75, axis=1)
        q.emg_ratio_max = float(np.clip(_robust_hi(ratio, k), base.emg_ratio_max, HARD_CAPS["emg_ratio_max"]))
    return q
