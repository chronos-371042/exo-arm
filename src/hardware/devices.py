"""Hardware descriptors and the joint <-> servo-pulse mapping.

Nothing in this module has been verified on physical hardware. Each profile has
`verified=False` and lists what must be confirmed against the vendor datasheet
before use. The arm firmware implementing transport.protocol is NOT included.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DeviceProfile:
    key: str
    name: str
    role: str
    links: tuple[str, ...]            # supported transports (host side)
    notes: str
    verified: bool = False
    to_verify: tuple[str, ...] = ()


DEVICES: dict[str, DeviceProfile] = {p.key: p for p in [
    DeviceProfile("atoms3", "M5Stack AtomS3 (ESP32-S3)", "arm controller MCU (runs servo firmware)",
                  ("serial", "udp", "mqtt", "ble"),
                  "Hosts the protocol endpoint; drives servos through the Motion Base.",
                  to_verify=("USB CDC enumeration and baud", "Wi-Fi UDP latency/jitter", "BLE MTU >= frame size")),
    DeviceProfile("atomic_motion_base_v1_2", "M5Stack ATOMIC Motion Base v1.2", "servo / DC-motor driver for AtomS3",
                  ("i2c-from-atoms3",),
                  "Servo channels driven by the Atom over I2C. Channel count, I2C address, pulse range and "
                  "supply limits must be taken from the official documentation before wiring.",
                  to_verify=("I2C address and register map", "servo pulse range", "servo supply current budget")),
    DeviceProfile("cardputer_zero_lite", "Cardputer Zero Lite", "handheld operator console (manual jog, stop key)",
                  ("udp", "ble", "serial"),
                  "Intended as a manual-override and software stop input. Product specifics were not available "
                  "while writing this code; treat as unverified.",
                  to_verify=("exact SoC / radio", "key scan latency")),
    DeviceProfile("rpi_pico", "Raspberry Pi Pico (RP2040)", "independent stop-button / watchdog node",
                  ("serial",),
                  "Candidate for a hardware watchdog that opens the servo-power relay when host heartbeats stop. "
                  "The relay itself must be part of a hard-wired E-stop chain.",
                  to_verify=("USB CDC framing", "relay driver wiring")),
    DeviceProfile("openbci_cyton", "OpenBCI Cyton (8 ch, 250 Hz)", "EEG amplifier", ("brainflow",),
                  "Accessed through BrainFlow (BoardIds.CYTON_BOARD). Only the BrainFlow synthetic board was "
                  "exercised in this repository.", to_verify=("dongle serial port", "channel montage")),
    DeviceProfile("openbci_ganglion", "OpenBCI Ganglion (4 ch, 200 Hz)", "EEG amplifier", ("brainflow",),
                  "Accessed through BrainFlow (BoardIds.GANGLION_BOARD).", to_verify=("BLE pairing",)),
    DeviceProfile("external_arm", "External robot arm", "actuator", ("serial", "udp", "mqtt", "ble"),
                  "Described by a URDF (kinematics.urdf.from_urdf) + an adapter speaking transport.protocol.",
                  to_verify=("vendor protocol adapter", "joint limit agreement with URDF")),
]}


@dataclass
class ServoChannel:
    joint: int
    channel: int
    pulse_min_us: float = 500.0       # pulse at angle_min
    pulse_max_us: float = 2500.0      # pulse at angle_max
    angle_min: float = -np.pi / 2
    angle_max: float = np.pi / 2
    direction: int = 1                # -1 if mounted mirrored
    offset: float = 0.0               # rad, mechanical zero calibration


@dataclass
class ServoMap:
    channels: list[ServoChannel] = field(default_factory=list)

    def to_pulses(self, q) -> dict[int, float]:
        """Joint angles (rad) -> {channel: pulse µs}. Raises if a joint is outside servo range."""
        out = {}
        for c in self.channels:
            a = c.direction * (float(q[c.joint]) - c.offset)
            if not c.angle_min - 1e-9 <= a <= c.angle_max + 1e-9:
                raise ValueError(f"joint {c.joint} angle {np.degrees(a):.1f} deg outside servo range")
            f = (a - c.angle_min) / (c.angle_max - c.angle_min)
            out[c.channel] = c.pulse_min_us + f * (c.pulse_max_us - c.pulse_min_us)
        return out

    def to_angles(self, pulses: dict[int, float], n: int) -> np.ndarray:
        q = np.full(n, np.nan)
        for c in self.channels:
            f = (pulses[c.channel] - c.pulse_min_us) / (c.pulse_max_us - c.pulse_min_us)
            q[c.joint] = (c.angle_min + f * (c.angle_max - c.angle_min)) * c.direction + c.offset
        return q
