"""Wire protocol between host and arm controller (serial / UDP / MQTT / BLE payloads).

Little-endian binary frames, CRC-32 protected:

  COMMAND  'EXC1' u32 seq  f64 t  f64 expires_in  u8 kind  u8 n  n×f32 q  n×f32 qd  f32 gripper  u32 crc
  TELEMETRY'EXT1' u32 seq  f64 t  u8 flags  u8 n  n×f32 q  n×f32 qd  f32 gripper  u32 crc
  HEARTBEAT'EXH1' u32 seq  f64 t  u32 crc

HEARTBEAT is sent by the host at a fixed rate even when actuation is disabled. It
carries no motion; it tells the device the host is alive (firmware should treat its
loss like command expiry: hold / brake) and lets a UDP device learn the host address.

kind: 0 motion, 1 hold, 2 stop.  flags bit0: device in fault, bit1: command timed out,
bit2: device e-stop input engaged.

The in-process HMAC of SafeCommand is verified on the host *before* encoding; the
device side relies on CRC, monotonically increasing seq, and `expires_in` (it must
hold position when no valid command arrives in time). The device firmware is NOT
part of this repository (see HARDWARE.md).
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

KINDS = {"motion": 0, "hold": 1, "stop": 2}
KINDS_INV = {v: k for k, v in KINDS.items()}
MAGIC_CMD, MAGIC_TEL, MAGIC_HB = b"EXC1", b"EXT1", b"EXH1"


class ProtocolError(ValueError):
    pass


def _crc(b: bytes) -> bytes:
    return struct.pack("<I", zlib.crc32(b) & 0xFFFFFFFF)


def encode_command(seq: int, t: float, expires_in: float, kind: str, q, qd, gripper: float) -> bytes:
    q, qd = np.asarray(q, "<f4"), np.asarray(qd, "<f4")
    body = MAGIC_CMD + struct.pack("<IddBB", seq & 0xFFFFFFFF, t, expires_in, KINDS[kind], len(q)) \
        + q.tobytes() + qd.tobytes() + struct.pack("<f", gripper)
    return body + _crc(body)


@dataclass
class CommandFrame:
    seq: int
    t: float
    expires_in: float
    kind: str
    q: np.ndarray
    qd: np.ndarray
    gripper: float


def decode_command(b: bytes) -> CommandFrame:
    if len(b) < 4 + 22 + 4 or b[:4] != MAGIC_CMD:
        raise ProtocolError("not a command frame")
    if _crc(b[:-4]) != b[-4:]:
        raise ProtocolError("CRC mismatch")
    seq, t, exp, kind, n = struct.unpack_from("<IddBB", b, 4)
    off = 4 + struct.calcsize("<IddBB")
    if len(b) != off + 8 * n + 4 + 4:
        raise ProtocolError("length mismatch")
    q = np.frombuffer(b, "<f4", n, off).astype(float)
    qd = np.frombuffer(b, "<f4", n, off + 4 * n).astype(float)
    (g,) = struct.unpack_from("<f", b, off + 8 * n)
    return CommandFrame(seq, t, exp, KINDS_INV[kind], q, qd, g)


def encode_telemetry(seq: int, t: float, flags: int, q, qd, gripper: float) -> bytes:
    q, qd = np.asarray(q, "<f4"), np.asarray(qd, "<f4")
    body = MAGIC_TEL + struct.pack("<IdBB", seq & 0xFFFFFFFF, t, flags, len(q)) + q.tobytes() + qd.tobytes() \
        + struct.pack("<f", gripper)
    return body + _crc(body)


@dataclass
class TelemetryFrame:
    seq: int
    t: float
    flags: int
    q: np.ndarray
    qd: np.ndarray
    gripper: float


def decode_telemetry(b: bytes) -> TelemetryFrame:
    if len(b) < 4 + 14 + 4 or b[:4] != MAGIC_TEL:
        raise ProtocolError("not a telemetry frame")
    if _crc(b[:-4]) != b[-4:]:
        raise ProtocolError("CRC mismatch")
    seq, t, flags, n = struct.unpack_from("<IdBB", b, 4)
    off = 4 + struct.calcsize("<IdBB")
    if len(b) != off + 8 * n + 4 + 4:
        raise ProtocolError("length mismatch")
    q = np.frombuffer(b, "<f4", n, off).astype(float)
    qd = np.frombuffer(b, "<f4", n, off + 4 * n).astype(float)
    (g,) = struct.unpack_from("<f", b, off + 8 * n)
    return TelemetryFrame(seq, t, flags, q, qd, g)


def encode_heartbeat(seq: int, t: float) -> bytes:
    body = MAGIC_HB + struct.pack("<Id", seq & 0xFFFFFFFF, t)
    return body + _crc(body)


def decode_heartbeat(b: bytes) -> tuple[int, float]:
    if len(b) != 4 + 12 + 4 or b[:4] != MAGIC_HB:
        raise ProtocolError("not a heartbeat frame")
    if _crc(b[:-4]) != b[-4:]:
        raise ProtocolError("CRC mismatch")
    seq, t = struct.unpack("<Id", b[4:16])
    return seq, t


# --- stream framing (serial/BLE): SLIP-style byte stuffing --------------------
END, ESC, ESC_END, ESC_ESC = 0xC0, 0xDB, 0xDC, 0xDD


def slip_encode(frame: bytes) -> bytes:
    out = bytearray([END])
    for x in frame:
        if x == END:
            out += bytes([ESC, ESC_END])
        elif x == ESC:
            out += bytes([ESC, ESC_ESC])
        else:
            out.append(x)
    out.append(END)
    return bytes(out)


class SlipDecoder:
    def __init__(self, max_len: int = 4096):
        self.buf = bytearray()
        self.esc = False
        self.max_len = max_len

    def feed(self, data: bytes) -> list[bytes]:
        frames = []
        for x in data:
            if x == END:
                if self.buf:
                    frames.append(bytes(self.buf))
                self.buf.clear()
                self.esc = False
            elif self.esc:
                self.buf.append(END if x == ESC_END else ESC if x == ESC_ESC else x)
                self.esc = False
            elif x == ESC:
                self.esc = True
            else:
                self.buf.append(x)
                if len(self.buf) > self.max_len:
                    self.buf.clear()
        return frames
