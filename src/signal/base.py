"""Signal-source abstraction: stream metadata, chunks, connection monitoring.

Every source declares its `SignalOrigin` (REAL / RECORDED / SYNTHETIC). The origin
travels with each chunk, each decoder estimate and each evaluation result so that
synthetic success can never be reported as real decoding.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from exoarm.core.types import ChannelType, ConnectionState, SignalOrigin, now


@dataclass(frozen=True)
class StreamInfo:
    fs: float
    ch_names: tuple[str, ...]
    ch_types: tuple[ChannelType, ...]
    origin: SignalOrigin
    device: str
    units: str = "uV"

    def __post_init__(self):
        if len(self.ch_names) != len(self.ch_types):
            raise ValueError("ch_names and ch_types length mismatch")
        if self.fs <= 0:
            raise ValueError("sampling frequency must be positive")

    @property
    def n_channels(self) -> int:
        return len(self.ch_names)

    def picks(self, kind: ChannelType) -> list[int]:
        return [i for i, t in enumerate(self.ch_types) if t is kind]

    def index(self, name: str) -> int:
        return self.ch_names.index(name)


@dataclass
class SignalChunk:
    data: np.ndarray            # (n_channels, n_samples), float64, µV
    timestamps: np.ndarray      # (n_samples,) seconds; source clock
    info: StreamInfo
    gap_samples: int = 0        # samples known to be missing before/within this chunk
    nan_samples: int = 0
    labels: np.ndarray | None = None   # optional ground truth (synthetic / annotated files only)

    @property
    def n_samples(self) -> int:
        return self.data.shape[1]

    @property
    def origin(self) -> SignalOrigin:
        return self.info.origin


@dataclass
class StreamHealth:
    state: ConnectionState = ConnectionState.DISCONNECTED
    samples_received: int = 0
    gap_samples: int = 0
    nan_samples: int = 0
    last_sample_time: float | None = None    # monotonic arrival time of last sample
    last_error: str | None = None
    events: list[tuple[float, str]] = field(default_factory=list)


class SignalSource(abc.ABC):
    """Base class. Subclasses implement `_open`, `_close`, `_pull`."""

    def __init__(self, info: StreamInfo, stall_timeout_s: float = 0.5,
                 clock: Callable[[], float] = now):
        self.info = info
        self.stall_timeout_s = stall_timeout_s
        self.clock = clock
        self.health = StreamHealth()

    # --- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._set_state(ConnectionState.CONNECTING)
        try:
            self._open()
        except Exception as exc:  # connection failure is a state, not a crash
            self.health.last_error = repr(exc)
            self._set_state(ConnectionState.ERROR)
            raise
        self._set_state(ConnectionState.STREAMING)
        self.health.last_sample_time = self.clock()

    def stop(self) -> None:
        try:
            self._close()
        finally:
            if self.health.state is not ConnectionState.ENDED:
                self._set_state(ConnectionState.DISCONNECTED)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # --- reading ---------------------------------------------------------
    def read(self) -> SignalChunk | None:
        """Return all samples that arrived since the last call (non-blocking)."""
        if self.health.state in (ConnectionState.DISCONNECTED, ConnectionState.ERROR,
                                 ConnectionState.ENDED):
            return None
        try:
            chunk = self._pull()
        except Exception as exc:
            self.health.last_error = repr(exc)
            self._set_state(ConnectionState.ERROR)
            return None
        t = self.clock()
        if chunk is None or chunk.n_samples == 0:
            if (self.health.state is ConnectionState.STREAMING
                    and self.health.last_sample_time is not None
                    and t - self.health.last_sample_time > self.stall_timeout_s):
                self._set_state(ConnectionState.STALLED)
            return None
        nan_mask = ~np.isfinite(chunk.data)
        chunk.nan_samples = int(nan_mask.any(axis=0).sum())
        self.health.samples_received += chunk.n_samples
        self.health.gap_samples += chunk.gap_samples
        self.health.nan_samples += chunk.nan_samples
        self.health.last_sample_time = t
        if self.health.state is ConnectionState.STALLED:
            self._set_state(ConnectionState.STREAMING)
        return chunk

    def _set_state(self, s: ConnectionState) -> None:
        if s is not self.health.state:
            self.health.events.append((self.clock(), s.value))
            self.health.state = s

    @abc.abstractmethod
    def _open(self) -> None: ...

    @abc.abstractmethod
    def _close(self) -> None: ...

    @abc.abstractmethod
    def _pull(self) -> SignalChunk | None: ...


def detect_timestamp_gaps(timestamps: np.ndarray, fs: float, prev_last: float | None) -> int:
    """Count missing samples from timestamp spacing (tolerates 50 % jitter)."""
    ts = np.asarray(timestamps, dtype=float)
    if prev_last is not None:
        ts = np.concatenate([[prev_last], ts])
    if ts.size < 2:
        return 0
    dt = np.diff(ts) * fs
    missing = np.round(dt[dt > 1.5]) - 1
    return int(missing.sum())


def detect_counter_gaps(counter: np.ndarray, prev: int | None, modulo: int = 256) -> int:
    """Count dropped packets from a wrapping package counter (BrainFlow/OpenBCI)."""
    c = np.asarray(counter, dtype=np.int64)
    if prev is not None:
        c = np.concatenate([[prev], c])
    if c.size < 2:
        return 0
    d = np.mod(np.diff(c), modulo)
    return int(np.clip(d - 1, 0, None).sum())
