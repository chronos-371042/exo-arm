"""Cue-based calibration protocol (Graz-style) and recorder.

Timeline: [baseline rest] then randomised trials, each:
    fixation (prepare) -> cue + imagery (label) -> inter-trial rest (jittered)
"rest" can be a cued class of its own: the user is told to relax during the cue.

The protocol is source-agnostic: with a live amplifier the `cue` callback shows /
sounds the instruction to the person; with the synthetic source the same callback
switches the generator's simulated mental state (a perfectly compliant "user").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from exoarm.calibration.dataset import Event, Recording
from exoarm.core.types import ConnectionState
from exoarm.signal.base import SignalSource


@dataclass
class ProtocolConfig:
    classes: tuple[str, ...] = ("rest", "left_hand", "right_hand")
    trials_per_class: int = 20
    baseline_s: float = 20.0
    fixation_s: float = 1.5
    cue_s: float = 4.0
    iti_s: tuple[float, float] = (1.5, 2.5)
    seed: int = 0


@dataclass
class Segment:
    t: float
    duration: float
    label: str           # "baseline", "fixation", "iti" or a class name
    trial_id: int | None


class CalibrationProtocol:
    def __init__(self, cfg: ProtocolConfig | None = None):
        self.cfg = cfg or ProtocolConfig()
        self.segments = self._plan()

    def _plan(self) -> list[Segment]:
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        order = np.repeat(np.arange(len(c.classes)), c.trials_per_class)
        rng.shuffle(order)
        segs, t = [Segment(0.0, c.baseline_s, "baseline", None)], c.baseline_s
        for k, cls in enumerate(order):
            segs.append(Segment(t, c.fixation_s, "fixation", None)); t += c.fixation_s
            segs.append(Segment(t, c.cue_s, c.classes[cls], k)); t += c.cue_s
            iti = float(rng.uniform(*c.iti_s))
            segs.append(Segment(t, iti, "iti", None)); t += iti
        return segs

    @property
    def duration(self) -> float:
        s = self.segments[-1]
        return s.t + s.duration

    def label_at(self, t: float) -> str:
        for s in self.segments:
            if s.t <= t < s.t + s.duration:
                return s.label
        return "iti"

    def run(self, source: SignalSource, sleep: Callable[[float], None], subject: str, session: str,
            cue: Callable[[str], None] | None = None, step_s: float = 0.05, run: str = "0") -> Recording:
        """Run the protocol against a started source. `sleep` advances (virtual or real) time."""
        fs = source.info.fs
        chunks, stamps = [], []
        cue_log: list[tuple[float, Segment]] = []
        t_start = source.clock()
        seg_i = 0
        while True:
            t = source.clock() - t_start
            while seg_i < len(self.segments) and self.segments[seg_i].t <= t:
                seg = self.segments[seg_i]
                if cue is not None:
                    cue(seg.label)
                cue_log.append((t_start + seg.t, seg))
                seg_i += 1
            ch = source.read()
            if ch is not None:
                chunks.append(ch.data)
                stamps.append(ch.timestamps)
            if source.health.state in (ConnectionState.ERROR, ConnectionState.DISCONNECTED):
                raise RuntimeError(f"signal lost during calibration: {source.health.last_error}")
            if t >= self.duration:
                break
            sleep(step_s)
        data = np.concatenate(chunks, axis=1)
        ts = np.concatenate(stamps)
        events = []
        for t_cue, seg in cue_log:
            if seg.label in ("fixation", "iti"):
                continue
            onset = int(np.searchsorted(ts, t_cue))
            dur = int(seg.duration * fs)
            if seg.label == "baseline":
                # split the baseline into pseudo-trials of cue length labelled "rest"
                n = int(seg.duration // self.cfg.cue_s)
                for j in range(n):
                    events.append(Event(onset + j * int(self.cfg.cue_s * fs), int(self.cfg.cue_s * fs), "rest",
                                        100_000 + j))
            else:
                events.append(Event(onset, dur, seg.label, seg.trial_id))
        return Recording(data=data, info=source.info, events=events, subject=subject, session=session, run=run)
