"""Fixed-capacity multichannel ring buffer with timestamps (no allocation per push)."""
from __future__ import annotations

import numpy as np


class RingBuffer:
    def __init__(self, n_channels: int, capacity: int):
        self.n_channels = n_channels
        self.capacity = int(capacity)
        self._data = np.zeros((n_channels, self.capacity))
        self._ts = np.full(self.capacity, np.nan)
        self._head = 0        # next write index
        self._count = 0
        self.total_written = 0

    def push(self, data: np.ndarray, timestamps: np.ndarray) -> None:
        data = np.asarray(data, dtype=float)
        n = data.shape[1]
        if n >= self.capacity:
            data, timestamps = data[:, -self.capacity:], timestamps[-self.capacity:]
            n = self.capacity
        idx = (self._head + np.arange(n)) % self.capacity
        self._data[:, idx] = data
        self._ts[idx] = timestamps
        self._head = (self._head + n) % self.capacity
        self._count = min(self._count + n, self.capacity)
        self.total_written += n

    def __len__(self) -> int:
        return self._count

    def latest(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Most recent n samples in chronological order. Raises if not enough data."""
        if n > self._count:
            raise ValueError(f"requested {n} samples, buffer holds {self._count}")
        idx = (self._head - n + np.arange(n)) % self.capacity
        return self._data[:, idx].copy(), self._ts[idx].copy()

    def clear(self) -> None:
        self._head = 0
        self._count = 0
        self._ts[:] = np.nan
