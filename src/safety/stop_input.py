"""Independent stop inputs (never derived from EEG classification).

A StopInput is any channel that can latch the supervisor into ESTOP: a keyboard
key in the CLI, a GPIO/serial push button on a microcontroller (hardware
module), or a software call. Multiple stop inputs can be registered; any one
of them triggers. Releasing an input does not resume anything.

Physical robots additionally need a hard-wired emergency-stop circuit that cuts
actuator power independently of this software (see SAFETY.md). This module is
not a substitute for it.
"""
from __future__ import annotations

import threading
from typing import Callable

from exoarm.core.types import now


class StopInput:
    def __init__(self, name: str, on_stop: Callable[[str], None], on_release: Callable[[], None] | None = None,
                 clock: Callable[[], float] = now):
        self.name = name
        self._on_stop = on_stop
        self._on_release = on_release
        self.clock = clock
        self.engaged = False
        self.t_pressed: float | None = None
        self._lock = threading.Lock()

    def press(self) -> None:
        with self._lock:
            self.engaged = True
            self.t_pressed = self.clock()
        self._on_stop(self.name)

    def release(self) -> None:
        with self._lock:
            self.engaged = False
        if self._on_release:
            self._on_release()


class StopBus:
    """Fan-in of several stop inputs onto one supervisor."""

    def __init__(self, supervisor):
        self.sup = supervisor
        self.inputs: dict[str, StopInput] = {}

    def add(self, name: str) -> StopInput:
        si = StopInput(name, self._stop, self._released, clock=self.sup.clock)
        self.inputs[name] = si
        return si

    def _stop(self, name: str) -> None:
        self.sup.estop(actor="stop_input", reason=f"stop input '{name}'")

    def _released(self) -> None:
        if not any(i.engaged for i in self.inputs.values()):
            self.sup.release_stop_input()
