"""Real-time intent decoder: stream -> causal filtering -> quality gate -> classifier
-> rejection logic -> IntentEstimate (with confidence, quality, timestamp, latency).

Decision rules (any one => Intent.REJECT, which never produces a robot command):
  * stream not STREAMING (stalled, error, ended) or too few samples
  * signal-quality report not ok (artefacts that could not be removed, gaps, NaN)
  * top posterior < confidence threshold or top-2 margin < margin threshold
  * Riemannian out-of-distribution z-score above limit (unknown input)
  * session adaptation in progress (adaptive pipelines only)

Session adaptation (pipelines rc_*): `begin_adaptation(seconds)` is called while the
user is instructed to rest. Every quality-ok window is collected (no labels used)
and, once `seconds` of clean data are available, classifier and OOD detector are
re-centred on that baseline. Until then every decision is REJECT. The profile object
is deep-copied first, so the stored calibration is never modified.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from exoarm.calibration.profile import UserProfile
from exoarm.core.types import ConnectionState, Intent, IntentEstimate, now
from exoarm.filter.design import OnlineFilter, mi_filter_bank
from exoarm.filter.quality import QualityAssessor, QualityConfig, QualityReport
from exoarm.signal.base import SignalChunk, SignalSource
from exoarm.signal.buffer import RingBuffer


@dataclass
class DecoderConfig:
    confidence_threshold: float = 0.70
    margin_threshold: float = 0.15
    ood_zscore_max: float = 3.0
    step_s: float = 0.25
    max_gap_samples: int = 5
    adaptation_min_windows: int = 20          # clean, non-overlapping-ish rest windows
    adaptation_timeout_factor: float = 3.0    # give up after factor x requested duration

    @classmethod
    def from_dict(cls, d: dict | None) -> "DecoderConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class OnlineDecoder:
    def __init__(self, profile: UserProfile, source: SignalSource, cfg: DecoderConfig | None = None,
                 quality_cfg: QualityConfig | None = None, filter_cfg: dict | None = None):
        profile.check_compatible(source.info.fs, source.info.ch_names)
        if profile.origin is not source.info.origin:
            # A profile calibrated on synthetic data must never silently drive a real stream.
            raise ValueError(f"profile origin {profile.origin.value} != stream origin {source.info.origin.value}")
        self.profile, self.source = profile, source
        self.cfg = cfg or DecoderConfig()
        info = source.info
        fs = info.fs
        self.win = int(round(profile.meta.window_s * fs))
        self.pad = int(round(profile.meta.pad_s * fs))
        broad, _ = mi_filter_bank(fs, filter_cfg or {})
        self.filter = OnlineFilter(broad, info.n_channels, settle_samples=int(1.0 * fs))
        self.buffer = RingBuffer(info.n_channels, self.win + self.pad + int(fs))
        self.raw_buffer = RingBuffer(info.n_channels, self.buffer.capacity)
        self.gap_buffer = RingBuffer(1, self.buffer.capacity)
        req = [profile.meta.ch_names[i] for i in profile.meta.eeg_idx]
        ignore = [profile.meta.ch_names[i] for i in profile.meta.excluded_channels]
        if quality_cfg is None and profile.meta.quality:
            quality_cfg = QualityConfig(**profile.meta.quality)       # per-user thresholds
        self.quality = QualityAssessor(info, quality_cfg, required_channels=req, ignore_channels=ignore)
        eog = profile.pipeline.named_steps["eog"]
        self._eog = eog if getattr(eog, "B_", None) is not None else None
        self.classes = [Intent(c) for c in profile.meta.classes]
        self._next_decision = None
        self.last_report: QualityReport | None = None
        self.history: list[IntentEstimate] = []
        self.adaptation: dict | None = None        # status of the current / last adaptation

    # ------------------------------------------------------------ adaptation
    def begin_adaptation(self, seconds: float = 60.0) -> None:
        """Start collecting an unlabelled rest baseline for session re-centering."""
        if not self.profile.adaptive:
            raise ValueError(f"pipeline {self.profile.meta.pipeline} is not adaptive; recalibrate instead")
        self.profile = copy.deepcopy(self.profile)
        self.adaptation = {"state": "collecting", "seconds": float(seconds), "t_start": self.source.clock(),
                           "windows": [], "last_t": -np.inf, "n_rejected": 0}

    @property
    def adapting(self) -> bool:
        return self.adaptation is not None and self.adaptation["state"] in ("collecting", "failed")

    def _adapt_step(self, x: np.ndarray, t_end: float, t0: float, score: float) -> IntentEstimate:
        a = self.adaptation
        if a["state"] == "failed":
            return self._reject("session adaptation failed: insufficient clean rest data", t0, score)
        # take windows at most every half window, so the baseline is not dominated by overlap
        if t_end - a["last_t"] >= 0.5 * self.profile.meta.window_s:
            a["windows"].append(x.copy())
            a["last_t"] = t_end
        elapsed = self.source.clock() - a["t_start"]
        need = max(self.cfg.adaptation_min_windows,
                   int(a["seconds"] / (0.5 * self.profile.meta.window_s)))
        if len(a["windows"]) >= need:
            self.profile.adapt(np.stack(a["windows"]))
            a.update(state="done", n_windows=len(a["windows"]), t_done=self.source.clock())
            a.pop("windows")
            return self._reject("session adaptation completed", t0, score)
        if elapsed > self.cfg.adaptation_timeout_factor * a["seconds"]:
            a["state"] = "failed"
        return self._reject(f"session adaptation in progress ({len(a['windows'])}/{need})", t0, score)

    def push(self, chunk: SignalChunk) -> None:
        y = self.filter.process(chunk.data)
        self.buffer.push(y, chunk.timestamps)
        self.raw_buffer.push(chunk.data, chunk.timestamps)
        gaps = np.zeros((1, chunk.n_samples))
        if chunk.gap_samples:
            gaps[0, 0] = chunk.gap_samples
        self.gap_buffer.push(gaps, chunk.timestamps)

    def poll(self) -> list[IntentEstimate]:
        """Read the source and emit decisions at the configured step rate."""
        chunk = self.source.read()
        if chunk is not None:
            self.push(chunk)
        out = []
        t = self.source.clock()
        if self._next_decision is None:
            self._next_decision = t + self.cfg.step_s
        while t >= self._next_decision:
            out.append(self.decide())
            self._next_decision += self.cfg.step_s
        self.history.extend(out)
        return out

    def _reject(self, reason: str, t0: float, quality: float = 0.0, proba=None, end_t: float = np.nan):
        probs = {c.value: float(p) for c, p in zip(self.classes, proba)} if proba is not None else {}
        conf = float(np.max(proba)) if proba is not None else 0.0
        return IntentEstimate(Intent.REJECT, conf, probs, quality, self.source.clock(), end_t,
                              now() - t0, self.source.info.origin, reason)

    def decide(self) -> IntentEstimate:
        t0 = now()
        state = self.source.health.state
        if state is not ConnectionState.STREAMING:
            return self._reject(f"stream {state.value}", t0)
        n = self.win + self.pad
        if len(self.buffer) < n or not self.filter.settled:
            return self._reject("insufficient data (filter settling)", t0)
        x, ts = self.buffer.latest(n)
        g, _ = self.gap_buffer.latest(self.win)
        gaps = int(g.sum())
        win = x[:, self.pad:]
        corrected = self._eog.transform(win[None])[0] if self._eog is not None else None
        raw, _ = self.raw_buffer.latest(self.win)
        rep = self.quality.assess(win, gap_samples=gaps, max_gap=self.cfg.max_gap_samples,
                                  eog_corrected=corrected, raw=raw)
        self.last_report = rep
        if not rep.ok:
            return self._reject("quality: " + "; ".join(rep.reasons), t0, rep.score, end_t=float(ts[-1]))
        if self.adapting:
            return self._adapt_step(x, float(ts[-1]), t0, rep.score)
        X = x[None]
        proba = self.profile.pipeline.predict_proba(X)[0]
        z = float(self.profile.ood.zscore(X)[0])
        srt = np.sort(proba)
        top, second = srt[-1], (srt[-2] if len(srt) > 1 else 0.0)
        if z > self.cfg.ood_zscore_max:
            return self._reject(f"out-of-distribution (z={z:.1f})", t0, rep.score, proba, float(ts[-1]))
        if top < self.cfg.confidence_threshold:
            return self._reject(f"low confidence {top:.2f}", t0, rep.score, proba, float(ts[-1]))
        if top - second < self.cfg.margin_threshold:
            return self._reject(f"ambiguous (margin {top - second:.2f})", t0, rep.score, proba, float(ts[-1]))
        intent = self.classes[int(np.argmax(proba))]
        return IntentEstimate(intent, float(top), {c.value: float(p) for c, p in zip(self.classes, proba)},
                              rep.score, self.source.clock(), float(ts[-1]), now() - t0,
                              self.source.info.origin, None)
