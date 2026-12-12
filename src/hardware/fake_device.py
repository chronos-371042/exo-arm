"""Software stand-in for an arm controller board, speaking the wire protocol.

Used to verify the host-side serial/UDP code paths without hardware. It models
what the real firmware must do: CRC + sequence check, first-order servo motion
with speed limit, hold position when commands expire, and periodic telemetry.
It is a test double, not a driver.
"""
from __future__ import annotations

import os
import socket
import threading
import time

import numpy as np

from exoarm.transport.protocol import (MAGIC_HB, ProtocolError, SlipDecoder, decode_command, decode_heartbeat,
                                       encode_telemetry, slip_encode)


class FakeServoDevice:
    def __init__(self, n_joints: int = 3, vmax: float = 1.5, rate_hz: float = 100.0, q0=None):
        self.q = np.zeros(n_joints) if q0 is None else np.asarray(q0, float).copy()
        self.qd = np.zeros(n_joints)
        self.target = self.q.copy()
        self.gripper = 1.0
        self.vmax, self.dt = vmax, 1.0 / rate_hz
        self.last_seq = -1
        self.deadline = 0.0
        self.timed_out = False
        self.rx_ok = self.rx_bad = self.rx_stale = self.rx_heartbeat = 0
        self.last_heartbeat: float | None = None
        self.rx_kinds: dict[str, int] = {}
        self.tel_seq = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def handle_frame(self, frame: bytes, t: float) -> None:
        if frame[:4] == MAGIC_HB:
            try:
                decode_heartbeat(frame)
            except ProtocolError:
                self.rx_bad += 1
                return
            self.rx_heartbeat += 1
            self.last_heartbeat = t
            return
        try:
            c = decode_command(frame)
        except ProtocolError:
            self.rx_bad += 1
            return
        if c.seq <= self.last_seq:
            self.rx_stale += 1
            return
        self.last_seq = c.seq
        self.rx_ok += 1
        self.rx_kinds[c.kind] = self.rx_kinds.get(c.kind, 0) + 1
        self.target = c.q.copy()
        self.gripper = c.gripper
        self.deadline = t + c.expires_in
        self.timed_out = False

    def update(self, t: float) -> None:
        if t > self.deadline and not self.timed_out:
            self.timed_out = True
            self.target = self.q.copy()
        step = np.clip(self.target - self.q, -self.vmax * self.dt, self.vmax * self.dt)
        self.qd = step / self.dt
        self.q = self.q + step

    def telemetry(self, t: float) -> bytes:
        self.tel_seq += 1
        return encode_telemetry(self.tel_seq, t, 2 if self.timed_out else 0, self.q, self.qd, self.gripper)

    # ---- serial (pty) ----------------------------------------------------
    def serve_pty(self) -> str:
        """Open a pseudo-terminal; returns the slave device path for SerialTransport."""
        import tty
        master, slave = os.openpty()
        tty.setraw(master)
        tty.setraw(slave)
        os.set_blocking(master, False)
        path = os.ttyname(slave)
        self._slave_fd = slave
        dec = SlipDecoder()

        def loop():
            while not self._stop.is_set():
                t = time.monotonic()
                try:
                    data = os.read(master, 4096)
                except BlockingIOError:
                    data = b""
                except OSError:
                    break
                for fr in dec.feed(data):
                    self.handle_frame(fr, t)
                self.update(t)
                try:
                    os.write(master, slip_encode(self.telemetry(t)))
                except OSError:
                    pass
                time.sleep(self.dt)
            os.close(master)
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return path

    # ---- UDP --------------------------------------------------------------
    def serve_udp(self, port: int = 0) -> int:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", port))
        s.setblocking(False)
        self._peer = None

        def loop():
            while not self._stop.is_set():
                t = time.monotonic()
                while True:
                    try:
                        data, addr = s.recvfrom(2048)
                    except BlockingIOError:
                        break
                    self._peer = addr
                    self.handle_frame(data, t)
                self.update(t)
                if self._peer:
                    s.sendto(self.telemetry(t), self._peer)
                time.sleep(self.dt)
            s.close()
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()
        return s.getsockname()[1]

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
