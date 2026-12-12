"""Transport abstraction: the only path from SafeCommands to an actuator.

A Transport (1) verifies every SafeCommand with the supervisor's verifier,
(2) refuses to send motion to *physical* devices unless actuation was explicitly
enabled (config + CLI flag), (3) returns telemetry as `Telemetry`. The core
system never knows whether it talks to MuJoCo, a serial servo board or MQTT.
"""
from __future__ import annotations

import abc
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from exoarm.core.types import JointState, Telemetry, now


@dataclass
class TransportStats:
    heartbeats: int = 0
    sent: int = 0
    refused_unverified: int = 0
    refused_actuation_disabled: int = 0
    send_errors: int = 0
    telemetry_frames: int = 0
    bad_frames: int = 0
    send_latency_s: list[float] = field(default_factory=list)


class Transport(abc.ABC):
    physical: bool = True        # False only for in-process simulators

    def __init__(self, verifier, clock: Callable[[], float] = now, actuation_enabled: bool = False):
        self.verifier = verifier
        self.clock = clock
        self.actuation_enabled = actuation_enabled
        self.stats = TransportStats()
        self.connected = False
        self.heartbeat_period = 0.2
        self._hb_seq = 0
        self._hb_next = -float("inf")

    def maybe_heartbeat(self, t: float) -> bool:
        """Send a heartbeat frame if one is due. Allowed with actuation disabled (no motion)."""
        if not self.physical or not self.connected or t < self._hb_next:
            return False
        from exoarm.transport.protocol import encode_heartbeat
        self._hb_next = t + self.heartbeat_period
        self._hb_seq += 1
        try:
            self._send_raw(encode_heartbeat(self._hb_seq, t))
        except Exception:
            self.stats.send_errors += 1
            return False
        self.stats.heartbeats += 1
        return True

    def _send_raw(self, frame: bytes) -> None:
        raise NotImplementedError

    def send(self, cmd) -> bool:
        if not self.verifier.verify(cmd, self.clock()):
            self.stats.refused_unverified += 1
            return False
        if self.physical and not self.actuation_enabled:
            # Telemetry-only mode: no command frame of any kind reaches the device. Even a
            # "hold" frame energises a hobby servo, so only heartbeats (no motion) are sent.
            self.stats.refused_actuation_disabled += 1
            return False
        t0 = now()
        try:
            self._send(cmd)
        except Exception:
            self.stats.send_errors += 1
            self.connected = False
            return False
        self.stats.send_latency_s.append(now() - t0)
        self.stats.sent += 1
        return True

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def close(self) -> None: ...

    @abc.abstractmethod
    def _send(self, cmd) -> None: ...

    @abc.abstractmethod
    def poll_telemetry(self) -> Telemetry | None: ...


def telemetry_from_frame(fr, n_expected: int | None = None) -> Telemetry:
    js = JointState(q=np.asarray(fr.q, float), qd=np.asarray(fr.qd, float), gripper=float(fr.gripper),
                    timestamp=float(fr.t))
    return Telemetry(joint=js, extra={"flags": fr.flags, "seq": fr.seq,
                                      "cmd_timed_out": bool(fr.flags & 2), "device_fault": bool(fr.flags & 1),
                                      "device_estop": bool(fr.flags & 4)})


class SimTransport(Transport):
    """In-process connection to the MuJoCo simulator."""

    physical = False

    def __init__(self, sim, verifier, clock: Callable[[], float] = now):
        super().__init__(verifier, clock, actuation_enabled=True)
        self.sim = sim

    def send(self, cmd) -> bool:
        # the simulator verifies with the same verifier itself (actuator-side check)
        t0 = now()
        ok = self.sim.apply(cmd, self.clock())
        if ok:
            self.stats.sent += 1
            self.stats.send_latency_s.append(now() - t0)
        else:
            self.stats.refused_unverified += 1
        return ok

    def connect(self) -> None:
        self.connected = True

    def close(self) -> None:
        self.connected = False

    def _send(self, cmd) -> None:  # pragma: no cover - send() overridden
        raise NotImplementedError

    def poll_telemetry(self) -> Telemetry | None:
        tel = self.sim.telemetry()
        if tel is not None:
            self.stats.telemetry_frames += 1
        return tel


class FaultInjectingTransport(Transport):
    """Wraps another transport to simulate latency, packet loss and disconnection."""

    def __init__(self, inner: Transport, delay_s: float = 0.0, drop_prob: float = 0.0, seed: int = 0):
        super().__init__(inner.verifier, inner.clock, inner.actuation_enabled)
        self.inner = inner
        self.physical = inner.physical
        self.delay_s = delay_s
        self.drop_prob = drop_prob
        self.disconnected = False
        self.rng = np.random.default_rng(seed)
        self._q: deque = deque()

    def _send_raw(self, frame: bytes) -> None:
        if self.disconnected:
            raise ConnectionError("link down (injected)")
        if self.rng.random() >= self.drop_prob:
            self.inner._send_raw(frame)

    def send(self, cmd) -> bool:
        if self.disconnected or self.rng.random() < self.drop_prob:
            self.stats.send_errors += 1
            return False
        self._q.append((self.clock() + self.delay_s, cmd))
        self._flush()
        return True

    def _flush(self):
        while self._q and self._q[0][0] <= self.clock():
            _, c = self._q.popleft()
            if self.inner.send(c):
                self.stats.sent += 1

    def connect(self) -> None:
        self.inner.connect()

    def close(self) -> None:
        self.inner.close()

    def _send(self, cmd) -> None:  # pragma: no cover
        raise NotImplementedError

    def poll_telemetry(self) -> Telemetry | None:
        self._flush()
        if self.disconnected:
            return None
        return self.inner.poll_telemetry()
