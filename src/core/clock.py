"""Clocks. `VirtualClock` lets closed-loop simulations run faster than real time
while every module still measures time through the same injectable interface."""
from __future__ import annotations

from exoarm.core.types import now


class VirtualClock:
    def __init__(self, t0: float = 0.0):
        self.t = float(t0)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> float:
        if dt < 0:
            raise ValueError("time cannot go backwards")
        self.t += dt
        return self.t


class WallClock:
    def __call__(self) -> float:
        return now()
