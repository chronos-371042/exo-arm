"""Artefact detection, EOG regression and per-window signal-quality assessment.

Policy (enforced by the decoder): a window whose QualityReport.ok is False is never
decoded. Artefacts that can be removed (ocular, via regression learned in
calibration) are removed; those that cannot (muscle activity overlapping the beta
band, saturation, flat/NaN channels used by the decoder) suspend estimation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps

from exoarm.core.types import ChannelType
from exoarm.filter.spectral import band_power, psd_welch
from exoarm.signal.base import StreamInfo

FRONTAL = ("Fp1", "Fp2", "AF3", "AF4", "AF7", "AF8", "Fpz")


@dataclass
class QualityReport:
    score: float
    ok: bool
    reasons: list[str] = field(default_factory=list)
    bad_channels: list[str] = field(default_factory=list)
    flags: dict[str, bool] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class QualityConfig:
    amplitude_max_uv: float = 150.0
    flat_std_uv: float = 0.5
    blink_threshold_uv: float = 80.0
    emg_ratio_max: float = 0.6
    line_ratio_max: float = 0.5
    bad_channel_fraction_max: float = 0.25
    min_score: float = 0.6
    clip_run_samples: int = 10

    @classmethod
    def from_dict(cls, d: dict | None) -> "QualityConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _longest_constant_run(x: np.ndarray) -> np.ndarray:
    """Longest run of identical consecutive samples per channel (saturation detection)."""
    same = np.diff(x, axis=-1) == 0
    out = np.zeros(x.shape[0], dtype=int)
    for i, row in enumerate(same):
        if not row.any():
            continue
        padded = np.concatenate([[0], row.astype(np.int8), [0]])
        d = np.diff(padded)
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        out[i] = (ends - starts).max() + 1
    return out


class EOGRegression:
    """Least-squares removal of ocular activity: EEG_clean = EEG - B · EOG.

    B is fitted on calibration data (which should contain blinks/saccades). Uses
    dedicated EOG channels when present, else frontal EEG channels as EOG proxies
    (in which case those proxies are excluded from correction).
    """

    def __init__(self, info: StreamInfo):
        eog = info.picks(ChannelType.EOG)
        if not eog:
            eog = [info.index(n) for n in FRONTAL if n in info.ch_names]
        self.eog_idx = eog
        self.eeg_idx = [i for i in info.picks(ChannelType.EEG) if i not in eog]
        self.B: np.ndarray | None = None

    @property
    def available(self) -> bool:
        return bool(self.eog_idx) and bool(self.eeg_idx)

    def fit(self, x: np.ndarray) -> "EOGRegression":
        """x: (n_ch, n) or (n_epochs, n_ch, n) high-passed data in µV."""
        if not self.available:
            return self
        if x.ndim == 3:
            x = np.concatenate(list(x), axis=1)
        E = x[self.eog_idx].T
        Y = x[self.eeg_idx].T
        self.B, *_ = np.linalg.lstsq(E - E.mean(0), Y - Y.mean(0), rcond=None)
        return self

    def apply(self, x: np.ndarray) -> np.ndarray:
        if self.B is None:
            return x
        y = np.array(x, copy=True)
        if x.ndim == 2:
            y[self.eeg_idx] -= (x[self.eog_idx].T @ self.B).T
        else:
            y[:, self.eeg_idx] -= np.einsum("ecn,cd->edn", x[:, self.eog_idx], self.B)
        return y


class QualityAssessor:
    """Assess one window of *high-passed* (≥1 Hz) data, before band-pass."""

    def __init__(self, info: StreamInfo, cfg: QualityConfig | None = None,
                 required_channels: list[str] | None = None, ignore_channels: list[str] | None = None):
        self.info = info
        self.cfg = cfg or QualityConfig()
        ignore = {info.index(n) for n in (ignore_channels or [])}
        self.eeg = [i for i in info.picks(ChannelType.EEG) if i not in ignore]
        self.eog = info.picks(ChannelType.EOG)
        self.emg = info.picks(ChannelType.EMG)
        self.frontal = [info.index(n) for n in FRONTAL if n in info.ch_names]
        names = required_channels or [info.ch_names[i] for i in self.eeg]
        self.required = [info.index(n) for n in names]
        self._lp = sps.butter(2, 4.0, "lowpass", fs=info.fs, output="sos")

    def assess(self, x: np.ndarray, gap_samples: int = 0, max_gap: int = 5,
               eog_corrected: np.ndarray | None = None, raw: np.ndarray | None = None) -> QualityReport:
        """x: high-passed window; raw: the same window unfiltered (used for flat-line and
        saturation checks, which filtering would mask). If raw is None, x is used."""
        c, fs = self.cfg, self.info.fs
        names = self.info.ch_names
        reasons: list[str] = []
        flags = dict(nan=False, flat=False, clip=False, amplitude=False, blink=False, saccade=False,
                     emg=False, line=False, gap=False)
        bad = set()

        finite = np.isfinite(x)
        nan_ch = [i for i in self.required if not finite[i].all()]
        if nan_ch:
            flags["nan"] = True
            bad.update(nan_ch)
            reasons.append("non-finite samples on " + ",".join(names[i] for i in nan_ch))
        xf = np.where(finite, x, 0.0)
        if gap_samples > max_gap:
            flags["gap"] = True
            reasons.append(f"{gap_samples} missing samples in window")

        rawf = xf if raw is None else np.where(np.isfinite(raw), raw, 0.0)
        std = rawf[self.eeg].std(axis=1)
        flat = [self.eeg[i] for i in np.where(std < c.flat_std_uv)[0]]
        if flat:
            flags["flat"] = True
            bad.update(flat)
            reasons.append("flat channel " + ",".join(names[i] for i in flat))
        run = _longest_constant_run((x if raw is None else raw)[self.eeg])
        clip = [self.eeg[i] for i in np.where(run >= c.clip_run_samples)[0] if self.eeg[i] not in flat]
        if clip:
            flags["clip"] = True
            bad.update(clip)
            reasons.append("saturation on " + ",".join(names[i] for i in clip))

        # ocular artefacts: low-frequency deflection on EOG (or frontal) channels
        ocular_idx = self.eog or self.frontal
        if ocular_idx:
            lf = sps.sosfiltfilt(self._lp, xf[ocular_idx], axis=1)  # within-window detector only
            p2p = lf.max(axis=1) - lf.min(axis=1)
            if p2p.max() > c.blink_threshold_uv:
                flags["blink"] = True
        # after optional EOG regression, check whether ocular residue remains on EEG
        target = eog_corrected if eog_corrected is not None else xf
        target = np.where(np.isfinite(target), target, 0.0)
        amp = np.abs(target[self.eeg]).max(axis=1)
        over = [self.eeg[i] for i in np.where(amp > c.amplitude_max_uv)[0]]
        if over:
            flags["amplitude"] = True
            bad.update(over)
            reasons.append("amplitude > %.0f µV on %s" % (c.amplitude_max_uv, ",".join(names[i] for i in over)))

        # muscle: high-frequency / motor-band power ratio
        f, p = psd_welch(xf[self.eeg], fs, seg_s=0.5)
        hf_hi = min(45.0, fs / 2 - 1)
        if hf_hi > 31:
            hf = band_power(f, p, (30.0, hf_hi))
            mb = band_power(f, p, (8.0, 30.0)) + 1e-9
            ratio = hf / mb
            emg_ch = np.where(ratio > c.emg_ratio_max)[0]
            if len(emg_ch) >= max(2, int(0.25 * len(self.eeg))):
                flags["emg"] = True
                reasons.append(f"muscle activity on {len(emg_ch)} channels")
        if self.emg:
            # dedicated EMG channel: burst = RMS far above its usual level
            rms = np.sqrt((xf[self.emg] ** 2).mean())
            if rms > 40.0:
                flags["emg"] = True
                reasons.append(f"EMG channel RMS {rms:.0f} µV")

        # mains interference (window is pre-notch? we measure what remains after notch too)
        line_ratio = 0.0
        tot = band_power(f, p, (1.0, min(45.0, fs / 2 - 1))) + 1e-9
        for lf0 in (50.0, 60.0):
            if lf0 + 2 < fs / 2:
                line_ratio = max(line_ratio, float(np.median(band_power(f, p, (lf0 - 2, lf0 + 2)) / tot)))
        if line_ratio > c.line_ratio_max:
            flags["line"] = True
            reasons.append(f"mains interference ratio {line_ratio:.2f}")

        bad_req = [i for i in bad if i in self.required]
        frac_bad = len(set(bad) & set(self.eeg)) / max(1, len(self.eeg))
        score = 1.0
        score -= 0.6 * min(1.0, frac_bad / max(c.bad_channel_fraction_max, 1e-6))
        score -= 0.35 * flags["emg"] + 0.15 * flags["line"] + 0.25 * flags["gap"]
        score -= 0.4 * (flags["blink"] and eog_corrected is None)
        score = float(np.clip(score, 0.0, 1.0))
        unresolved_blink = flags["blink"] and (eog_corrected is None or flags["amplitude"])
        if unresolved_blink:
            reasons.append("ocular artefact not removed")
        ok = (not bad_req and not flags["emg"] and not flags["gap"] and not unresolved_blink
              and frac_bad <= c.bad_channel_fraction_max and score >= c.min_score)
        if bad_req and "decoder channel" not in " ".join(reasons):
            reasons.append("bad decoder channel(s): " + ",".join(names[i] for i in bad_req))
        return QualityReport(score=score, ok=ok, reasons=reasons, bad_channels=[names[i] for i in sorted(bad)],
                             flags=flags, metrics={"line_ratio": line_ratio, "bad_fraction": frac_bad,
                                                   "max_abs_uv": float(amp.max()) if amp.size else 0.0})
