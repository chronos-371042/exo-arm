"""FEEDBACK — return robot state to the human.

Events published on the FeedbackBus fan out to sinks:
  ConsoleSink   visual text HUD (joint angles, grasp, state, confidence)
  AudioSink     short synthesized tones per event (macOS `afplay`, non-blocking)
  HapticSink    vibration patterns through a HapticDevice interface
  RecorderSink  keeps everything (tests, reports)

No electrical stimulation of the body is implemented or supported.
"""
from __future__ import annotations

import abc
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from exoarm.core.types import now

EVENTS = ("joint_state", "grasp", "motion_complete", "motion_cancelled", "fault", "estop", "state",
          "intent", "confidence", "stop_response", "contact_force")


@dataclass
class FeedbackEvent:
    kind: str
    t: float
    data: dict = field(default_factory=dict)


class Sink(abc.ABC):
    @abc.abstractmethod
    def handle(self, ev: FeedbackEvent) -> None: ...


class FeedbackBus:
    def __init__(self, clock: Callable[[], float] = now):
        self.clock = clock
        self.sinks: list[Sink] = []

    def add(self, sink: Sink) -> Sink:
        self.sinks.append(sink)
        return sink

    def publish(self, kind: str, data: dict | None = None) -> None:
        if kind not in EVENTS:
            raise ValueError(f"unknown feedback event {kind}")
        ev = FeedbackEvent(kind, self.clock(), data or {})
        for s in self.sinks:
            try:
                s.handle(ev)
            except Exception:       # feedback must never take the control loop down
                pass


class RecorderSink(Sink):
    def __init__(self):
        self.events: list[FeedbackEvent] = []

    def handle(self, ev):
        self.events.append(ev)

    def of(self, kind: str) -> list[FeedbackEvent]:
        return [e for e in self.events if e.kind == kind]


class ConsoleSink(Sink):
    def __init__(self, write: Callable[[str], None] = print, joint_every_s: float = 0.5):
        self.write = write
        self.joint_every = joint_every_s
        self._last_joint = -1e9

    def handle(self, ev):
        d = ev.data
        if ev.kind == "joint_state":
            if ev.t - self._last_joint < self.joint_every:
                return
            self._last_joint = ev.t
            q = " ".join(f"{np.degrees(x):6.1f}" for x in d["q"])
            self.write(f"[{ev.t:7.2f}] q(deg)=[{q}] grip={d['gripper']:.2f} ee={np.round(d['ee'], 3).tolist()} "
                       f"state={d.get('state', '?')}")
        elif ev.kind == "intent":
            self.write(f"[{ev.t:7.2f}] intent {d['intent']:<10} conf={d['confidence']:.2f} q={d['quality']:.2f}"
                       + (f"  ({d['reason']})" if d.get("reason") else ""))
        else:
            self.write(f"[{ev.t:7.2f}] {ev.kind.upper()}: {d}")


def _tone(freq: float, dur: float, fs: int = 22050) -> np.ndarray:
    t = np.arange(int(fs * dur)) / fs
    env = np.minimum(1, np.minimum(t, dur - t) / 0.01)
    return (0.3 * np.sin(2 * np.pi * freq * t) * env * 32767).astype(np.int16)


class AudioSink(Sink):
    """Earcons: rising = complete, low double = fault, high = grasp. Uses macOS `afplay`."""

    PATTERNS = {"motion_complete": [(880, 0.08), (1175, 0.1)], "grasp": [(1320, 0.12)],
                "fault": [(220, 0.2), (0, 0.05), (220, 0.2)], "estop": [(180, 0.5)],
                "motion_cancelled": [(440, 0.15)]}

    def __init__(self, player: str | None = None):
        self.player = player or shutil.which("afplay")
        self._dir = tempfile.mkdtemp(prefix="exoarm_audio_")
        self._files = {}
        for k, pat in self.PATTERNS.items():
            samples = np.concatenate([_tone(f, d) if f else np.zeros(int(22050 * d), np.int16) for f, d in pat])
            path = os.path.join(self._dir, f"{k}.wav")
            with wave.open(path, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(22050)
                w.writeframes(samples.tobytes())
            self._files[k] = path
        self.played: list[str] = []

    def handle(self, ev):
        f = self._files.get(ev.kind)
        if f is None:
            return
        self.played.append(ev.kind)
        if self.player:
            threading.Thread(target=subprocess.run, args=([self.player, f],),
                             kwargs={"check": False, "capture_output": True}, daemon=True).start()


class HapticDevice(abc.ABC):
    """Vibration actuator interface (e.g. ERM/LRA motor on a wristband MCU)."""

    @abc.abstractmethod
    def vibrate(self, pattern: list[tuple[float, float]]) -> None:
        """pattern: [(intensity 0..1, duration s), ...]"""


class RecordingHaptic(HapticDevice):
    def __init__(self):
        self.patterns: list[list[tuple[float, float]]] = []

    def vibrate(self, pattern):
        for inten, dur in pattern:
            if not (0 <= inten <= 1 and 0 < dur <= 2.0):
                raise ValueError("haptic pattern out of bounds")
        self.patterns.append(pattern)


class HapticSink(Sink):
    PATTERNS = {"grasp": [(0.6, 0.15)], "motion_complete": [(0.3, 0.08)],
                "fault": [(1.0, 0.3), (0.0, 0.1), (1.0, 0.3)], "estop": [(1.0, 0.6)]}

    def __init__(self, device: HapticDevice):
        self.device = device

    def handle(self, ev):
        if ev.kind == "contact_force":
            f = float(ev.data.get("force", 0.0))
            self.device.vibrate([(min(1.0, f / 10.0), 0.05)])   # grip force -> vibration intensity
        elif ev.kind in self.PATTERNS:
            self.device.vibrate(self.PATTERNS[ev.kind])
