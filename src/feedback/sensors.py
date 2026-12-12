"""Extension points for force / pressure / tactile sensors.

Only `SimFingerTouch` (MuJoCo touch sensors on the finger pads) is implemented
and exercised; the abstract classes define what real sensor drivers must provide.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np


@dataclass
class SensorReading:
    t: float
    values: np.ndarray
    unit: str
    valid: bool = True


class ForceSensor(abc.ABC):
    unit = "N"

    @abc.abstractmethod
    def read(self) -> SensorReading: ...


class PressureSensor(abc.ABC):
    unit = "kPa"

    @abc.abstractmethod
    def read(self) -> SensorReading: ...


class TactileArray(abc.ABC):
    unit = "a.u."
    shape: tuple[int, int] = (1, 1)

    @abc.abstractmethod
    def read(self) -> SensorReading: ...


class SimFingerTouch(ForceSensor):
    """Normal contact force on the left/right finger pads from the simulator."""

    def __init__(self, sim):
        self.sim = sim

    def read(self) -> SensorReading:
        d = self.sim.data
        v = np.array([d.sensor("touch_left").data[0], d.sensor("touch_right").data[0]])
        return SensorReading(self.sim.time, v, self.unit, bool(np.all(np.isfinite(v))))
