"""Physical-link transports. Verification status (see HARDWARE.md):

  SerialTransport  tested end-to-end against hardware.fake_device over a POSIX
                   pseudo-terminal (same pyserial code path as a USB CDC device).
                   NOT tested with a real microcontroller.
  UdpTransport     (Wi-Fi) tested end-to-end against fake_device on localhost.
                   NOT tested over a real Wi-Fi link / device.
  MqttTransport    encodes/decodes the same frames over paho-mqtt topics.
                   NOT tested (no broker / device available).
  BleTransport     writes frames to a GATT characteristic with bleak.
                   NOT tested (no BLE peripheral available).
"""
from __future__ import annotations

import queue
import socket
import threading
from typing import Callable

from exoarm.core.types import Telemetry, now
from exoarm.transport.base import Transport, telemetry_from_frame
from exoarm.transport.protocol import (ProtocolError, SlipDecoder, decode_telemetry, encode_command,
                                       slip_encode)


def _frame(cmd) -> bytes:
    return encode_command(cmd.seq, cmd.t, cmd.expires - cmd.t, cmd.kind, cmd.q, cmd.qd, cmd.gripper)


class SerialTransport(Transport):
    def __init__(self, port: str, verifier, baudrate: int = 115200, clock: Callable[[], float] = now,
                 actuation_enabled: bool = False):
        super().__init__(verifier, clock, actuation_enabled)
        self.port, self.baudrate = port, baudrate
        self._ser = None
        self._dec = SlipDecoder()
        self._latest: Telemetry | None = None

    def connect(self) -> None:
        import serial
        self._ser = serial.Serial(self.port, self.baudrate, timeout=0, write_timeout=0.05)
        self.connected = True

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
        self.connected = False

    def _send(self, cmd) -> None:
        self._send_raw(_frame(cmd))

    def _send_raw(self, frame: bytes) -> None:
        self._ser.write(slip_encode(frame))

    def poll_telemetry(self) -> Telemetry | None:
        if self._ser is None:
            return None
        data = self._ser.read(4096)
        tel = None
        for fr in self._dec.feed(data):
            try:
                tel = telemetry_from_frame(decode_telemetry(fr))
                self.stats.telemetry_frames += 1
            except ProtocolError:
                self.stats.bad_frames += 1
        return tel


class UdpTransport(Transport):
    """Wi-Fi link: one datagram per frame (no SLIP)."""

    def __init__(self, host: str, port: int, verifier, local_port: int = 0, clock: Callable[[], float] = now,
                 actuation_enabled: bool = False):
        super().__init__(verifier, clock, actuation_enabled)
        self.addr = (host, port)
        self.local_port = local_port
        self._sock = None

    def connect(self) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("0.0.0.0" if self.addr[0] not in ("127.0.0.1", "localhost") else "127.0.0.1", self.local_port))
        s.setblocking(False)
        self._sock = s
        self.connected = True

    @property
    def local_address(self):
        return self._sock.getsockname()

    def close(self) -> None:
        if self._sock:
            self._sock.close()
        self.connected = False

    def _send(self, cmd) -> None:
        self._send_raw(_frame(cmd))

    def _send_raw(self, frame: bytes) -> None:
        self._sock.sendto(frame, self.addr)

    def poll_telemetry(self) -> Telemetry | None:
        tel = None
        while True:
            try:
                data, _ = self._sock.recvfrom(2048)
            except (BlockingIOError, OSError):
                break
            try:
                tel = telemetry_from_frame(decode_telemetry(data))
                self.stats.telemetry_frames += 1
            except ProtocolError:
                self.stats.bad_frames += 1
        return tel


class MqttTransport(Transport):
    """UNVERIFIED. Topics: <prefix>/cmd (host->device), <prefix>/tel (device->host). QoS 0
    (latest-wins; stale commands are useless and expire on the device anyway)."""

    def __init__(self, broker: str, verifier, port: int = 1883, prefix: str = "exoarm",
                 clock: Callable[[], float] = now, actuation_enabled: bool = False):
        super().__init__(verifier, clock, actuation_enabled)
        self.broker, self.port, self.prefix = broker, port, prefix
        self._client = None
        self._rx: queue.Queue = queue.Queue(maxsize=256)

    def connect(self) -> None:
        import paho.mqtt.client as mqtt
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        c.on_message = lambda cl, ud, msg: self._rx.put_nowait(msg.payload) if not self._rx.full() else None
        c.connect(self.broker, self.port, keepalive=5)
        c.subscribe(f"{self.prefix}/tel", qos=0)
        c.loop_start()
        self._client = c
        self.connected = True

    def close(self) -> None:
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
        self.connected = False

    def _send(self, cmd) -> None:
        self._send_raw(_frame(cmd))

    def _send_raw(self, frame: bytes) -> None:
        self._client.publish(f"{self.prefix}/cmd", frame, qos=0)

    def poll_telemetry(self) -> Telemetry | None:
        tel = None
        while not self._rx.empty():
            try:
                tel = telemetry_from_frame(decode_telemetry(self._rx.get_nowait()))
                self.stats.telemetry_frames += 1
            except ProtocolError:
                self.stats.bad_frames += 1
        return tel


class BleTransport(Transport):
    """UNVERIFIED. Writes SLIP frames to a GATT characteristic (write-without-response) and
    receives telemetry notifications. bleak is asyncio-based; it runs in its own thread."""

    def __init__(self, address: str, verifier, cmd_char: str, tel_char: str,
                 clock: Callable[[], float] = now, actuation_enabled: bool = False):
        super().__init__(verifier, clock, actuation_enabled)
        self.address, self.cmd_char, self.tel_char = address, cmd_char, tel_char
        self._loop = None
        self._client = None
        self._dec = SlipDecoder()
        self._rx: queue.Queue = queue.Queue(maxsize=256)

    def connect(self) -> None:
        import asyncio

        from bleak import BleakClient
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

        async def _go():
            c = BleakClient(self.address)
            await c.connect()
            await c.start_notify(self.tel_char, lambda _h, data: self._rx.put_nowait(bytes(data)))
            return c
        self._client = asyncio.run_coroutine_threadsafe(_go(), self._loop).result(timeout=15)
        self.connected = True

    def close(self) -> None:
        import asyncio
        if self._client is not None:
            asyncio.run_coroutine_threadsafe(self._client.disconnect(), self._loop).result(timeout=5)
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        self.connected = False

    def _send(self, cmd) -> None:
        self._send_raw(_frame(cmd))

    def _send_raw(self, frame: bytes) -> None:
        import asyncio
        asyncio.run_coroutine_threadsafe(
            self._client.write_gatt_char(self.cmd_char, slip_encode(frame), response=False), self._loop)

    def poll_telemetry(self) -> Telemetry | None:
        tel = None
        while not self._rx.empty():
            for fr in self._dec.feed(self._rx.get_nowait()):
                try:
                    tel = telemetry_from_frame(decode_telemetry(fr))
                    self.stats.telemetry_frames += 1
                except ProtocolError:
                    self.stats.bad_frames += 1
        return tel
