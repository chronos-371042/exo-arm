"""FFT / PSD / band-power analysis and motor-related (mu, beta) ERD features."""
from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy.integrate import trapezoid

DEFAULT_BANDS = {
    "delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
    "mu": (8.0, 12.0), "beta": (13.0, 30.0), "gamma": (30.0, 45.0),
}


def fft_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """One-sided amplitude spectrum (Hann window), amplitude in input units."""
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    w = np.hanning(n)
    spec = np.fft.rfft((x - x.mean(-1, keepdims=True)) * w, axis=-1)
    amp = 2.0 * np.abs(spec) / w.sum()
    return np.fft.rfftfreq(n, 1 / fs), amp


def psd_welch(x: np.ndarray, fs: float, seg_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    n = x.shape[-1]
    nperseg = int(min(n, max(16, seg_s * fs)))
    return sps.welch(x, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)


def band_power(f: np.ndarray, pxx: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    lo, hi = band
    m = (f >= lo) & (f <= hi)
    if m.sum() < 2:
        return np.full(pxx.shape[:-1], np.nan)
    return trapezoid(pxx[..., m], f[m], axis=-1)


def band_powers(x: np.ndarray, fs: float, bands: dict | None = None, relative: bool = False,
                seg_s: float = 1.0) -> dict[str, np.ndarray]:
    """Absolute (µV²) or relative band power per channel for each band below Nyquist."""
    bands = bands or DEFAULT_BANDS
    f, p = psd_welch(x, fs, seg_s)
    out = {}
    for name, (lo, hi) in bands.items():
        if hi >= fs / 2:
            continue
        out[name] = band_power(f, p, (lo, hi))
    if relative:
        total = band_power(f, p, (1.0, min(45.0, fs / 2 - 1)))
        out = {k: v / total for k, v in out.items()}
    return out


def erd_percent(power: np.ndarray, baseline_power: np.ndarray) -> np.ndarray:
    """Event-related (de)synchronisation in %: negative = power decrease (ERD)."""
    return 100.0 * (power - baseline_power) / baseline_power


def log_bandpower_features(x: np.ndarray, fs: float, bands=("mu", "beta")) -> np.ndarray:
    """Per-epoch log mu/beta power per channel -> (n_epochs, n_ch * n_bands)."""
    x = np.atleast_3d(x) if x.ndim == 2 else x
    feats = []
    for b in bands:
        lo, hi = DEFAULT_BANDS[b]
        f, p = psd_welch(x, fs)
        feats.append(np.log(band_power(f, p, (lo, hi)) + 1e-12))
    return np.concatenate(feats, axis=-1)
