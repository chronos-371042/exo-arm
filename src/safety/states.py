"""Safety state machine: DISARMED / CALIBRATING / READY / ACTIVE / FAULT / ESTOP.

* Power-up state is always DISARMED.
* Only ACTIVE permits motion commands.
* FAULT and ESTOP are latched: they are left only through an explicit operator
  action into DISARMED, never automatically and never directly into READY/ACTIVE.
* ESTOP outranks everything, including FAULT.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Callable


class SafetyState(str, enum.Enum):
    DISARMED = "DISARMED"
    CALIBRATING = "CALIBRATING"
    READY = "READY"
    ACTIVE = "ACTIVE"
    FAULT = "FAULT"
    ESTOP = "ESTOP"


S = SafetyState
# (from, to) -> who may cause it: "operator" (explicit human action) or "system" (automatic)
TRANSITIONS: dict[tuple[SafetyState, SafetyState], set[str]] = {
    (S.DISARMED, S.CALIBRATING): {"operator"},
    (S.CALIBRATING, S.DISARMED): {"operator", "system"},
    (S.DISARMED, S.READY): {"operator"},
    (S.READY, S.ACTIVE): {"operator"},
    (S.ACTIVE, S.READY): {"operator", "system"},     # pause / degraded-signal stop (no auto resume)
    (S.READY, S.DISARMED): {"operator"},
    (S.ACTIVE, S.DISARMED): {"operator"},
    (S.FAULT, S.DISARMED): {"operator"},             # reset after the cause is cleared
    (S.ESTOP, S.DISARMED): {"operator"},             # release after stop input is released
}
for _s in (S.DISARMED, S.CALIBRATING, S.READY, S.ACTIVE):
    TRANSITIONS[(_s, S.FAULT)] = {"system", "operator"}
for _s in (S.DISARMED, S.CALIBRATING, S.READY, S.ACTIVE, S.FAULT):
    TRANSITIONS[(_s, S.ESTOP)] = {"system", "operator", "stop_input"}


@dataclass
class Transition:
    t: float
    src: SafetyState
    dst: SafetyState
    actor: str
    reason: str


@dataclass
class StateMachine:
    clock: Callable[[], float]
    state: SafetyState = SafetyState.DISARMED
    history: list[Transition] = field(default_factory=list)
    refused: list[Transition] = field(default_factory=list)
    listeners: list[Callable[[Transition], None]] = field(default_factory=list)

    def can(self, dst: SafetyState, actor: str) -> bool:
        return actor in TRANSITIONS.get((self.state, dst), set())

    def request(self, dst: SafetyState, actor: str, reason: str) -> bool:
        if dst is self.state:
            return True
        tr = Transition(self.clock(), self.state, dst, actor, reason)
        if not self.can(dst, actor):
            self.refused.append(tr)
            return False
        self.state = dst
        self.history.append(tr)
        for cb in self.listeners:
            cb(tr)
        return True
