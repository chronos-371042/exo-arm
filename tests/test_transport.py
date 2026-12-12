import time

import numpy as np
import pytest

from exoarm.core.clock import VirtualClock
from exoarm.core.types import CommandSource
from exoarm.hardware.devices import DEVICES, ServoChannel, ServoMap
from exoarm.hardware.fake_device import FakeServoDevice
from exoarm.safety.supervisor import MotionRequest, SafetyConfig, SafetySupervisor
from exoarm.transport.protocol import (ProtocolError, SlipDecoder, decode_command, decode_telemetry,
                                       encode_command, encode_telemetry, slip_encode)


def test_command_frame_roundtrip_and_crc():
    b = encode_command(7, 1.5, 0.5, "motion", [0.1, 0.2, 0.3], [0, 1, 2], 0.4)
    f = decode_command(b)
    assert f.seq == 7 and f.kind == "motion" and np.allclose(f.q, [0.1, 0.2, 0.3], atol=1e-6)
    bad = bytearray(b); bad[10] ^= 0xFF
    with pytest.raises(ProtocolError):
        decode_command(bytes(bad))
    t = encode_telemetry(3, 2.0, 2, [1, 2, 3], [0, 0, 0], 1.0)
    assert decode_telemetry(t).flags == 2


def test_slip_framing_with_special_bytes():
    frames = [bytes([0xC0, 0xDB, 1, 2]), b"hello", bytes(range(256))]
    stream = b"".join(slip_encode(f) for f in frames)
    dec = SlipDecoder()
    out = []
    for i in range(0, len(stream), 7):            # arbitrary chunking
        out += dec.feed(stream[i:i + 7])
    assert out == frames


def _sup(kin):
    from exoarm.core.types import JointState
    clk = VirtualClock()
    sup = SafetySupervisor(kin, SafetyConfig(), clk)
    sup.observe_telemetry(JointState(kin.spec.home, np.zeros(3), 1.0, 0.0))
    sup.arm(); sup.activate()
    return sup, clk


def test_physical_transport_refuses_motion_when_actuation_disabled(kin):
    from exoarm.transport.links import UdpTransport
    sup, clk = _sup(kin)
    tr = UdpTransport("127.0.0.1", 9, sup.verifier, clock=clk)     # port 9: discard
    tr.connect()
    cmd = sup.authorize(MotionRequest(kin.spec.home, np.zeros(3), 1.0, CommandSource.MANUAL)).command
    assert not tr.send(cmd)
    assert tr.stats.refused_actuation_disabled == 1
    hold = sup.hold_command()
    assert not tr.send(hold)                   # telemetry-only: no command frame of any kind
    assert tr.maybe_heartbeat(clk())           # heartbeats (no motion) still go out
    tr.close()


def test_transport_refuses_unsigned(kin):
    import dataclasses
    from exoarm.transport.links import UdpTransport
    sup, clk = _sup(kin)
    tr = UdpTransport("127.0.0.1", 9, sup.verifier, clock=clk, actuation_enabled=True)
    tr.connect()
    cmd = sup.authorize(MotionRequest(kin.spec.home, np.zeros(3), 1.0, CommandSource.MANUAL)).command
    assert not tr.send(dataclasses.replace(cmd, q=(0.0, 0.0, 0.0)))
    assert tr.stats.refused_unverified == 1
    tr.close()


def _drive(kin, transport_factory, device: FakeServoDevice):
    """Real-time loop over a real OS link (pty or UDP socket) to the fake device."""
    from exoarm.core.types import now
    sup = SafetySupervisor(kin, SafetyConfig(), now)
    tr = transport_factory(sup)
    tr.connect()
    tel = None
    t_end = now() + 2.0
    while tel is None and now() < t_end:
        tr.send(sup.hold_command() or sup._sign(kin.spec.home, np.zeros(3), 1.0, "safety", "hold"))
        time.sleep(0.02)
        tel = tr.poll_telemetry()
    assert tel is not None, "no telemetry over link"
    sup.observe_telemetry(tel.joint)
    assert sup.arm() and sup.activate()
    target = kin.spec.home + np.array([0.3, 0.0, 0.0])
    q = np.asarray(tel.joint.q, float)
    t0 = now()
    while now() - t0 < 1.5:
        q = q + np.clip(target - q, -0.01, 0.01)
        d = sup.authorize(MotionRequest(q, np.zeros(3), 1.0, CommandSource.MANUAL))
        assert d.allowed, d.reasons
        assert tr.send(d.command)
        time.sleep(0.01)
        t = tr.poll_telemetry()
        if t is not None:
            sup.observe_telemetry(t.joint)
            tel = t
    tr.close()
    return tel


def test_serial_link_end_to_end_with_fake_device(kin):
    pytest.importorskip("serial")
    from exoarm.transport.links import SerialTransport
    dev = FakeServoDevice(q0=kin.spec.home)
    port = dev.serve_pty()
    try:
        tel = _drive(kin, lambda sup: SerialTransport(port, sup.verifier, actuation_enabled=True), dev)
        assert dev.rx_ok > 50 and dev.rx_bad == 0
        assert abs(tel.joint.q[0] - (kin.spec.home[0] + 0.3)) < 0.05
    finally:
        dev.stop()


def test_udp_link_end_to_end_with_fake_device(kin):
    from exoarm.transport.links import UdpTransport
    dev = FakeServoDevice(q0=kin.spec.home)
    port = dev.serve_udp()
    try:
        tel = _drive(kin, lambda sup: UdpTransport("127.0.0.1", port, sup.verifier, actuation_enabled=True), dev)
        assert abs(tel.joint.q[0] - (kin.spec.home[0] + 0.3)) < 0.05
    finally:
        dev.stop()


def test_fake_device_holds_when_commands_expire():
    dev = FakeServoDevice()
    dev.handle_frame(encode_command(1, 0.0, 0.1, "motion", [1, 0, 0], [0, 0, 0], 1.0), t=0.0)
    for k in range(5):
        dev.update(0.01 * k)
    moving = dev.q.copy()
    dev.update(0.5)                                # deadline passed
    assert dev.timed_out and np.allclose(dev.target, dev.q)
    assert moving[0] > 0


def test_servo_map_roundtrip_and_range():
    m = ServoMap([ServoChannel(0, 3), ServoChannel(1, 4, direction=-1, offset=0.1)])
    q = np.array([0.5, -0.3, 0.0])
    p = m.to_pulses(q)
    assert 500 <= p[3] <= 2500
    assert np.allclose(m.to_angles(p, 3)[:2], q[:2])
    with pytest.raises(ValueError):
        m.to_pulses(np.array([3.0, 0, 0]))


def test_device_profiles_are_marked_unverified():
    assert all(not d.verified for d in DEVICES.values())
    assert {"atoms3", "atomic_motion_base_v1_2", "cardputer_zero_lite", "rpi_pico", "openbci_cyton",
            "external_arm"} <= set(DEVICES)


def test_heartbeat_frame_roundtrip_and_crc():
    from exoarm.transport.protocol import decode_heartbeat, encode_heartbeat
    b = encode_heartbeat(7, 1.25)
    assert decode_heartbeat(b) == (7, 1.25)
    with pytest.raises(ProtocolError):
        decode_heartbeat(b[:-1] + bytes([b[-1] ^ 1]))


def test_udp_telemetry_only_mode_via_heartbeat(kin):
    """Actuation disabled: no motion frame is ever sent, but heartbeats let the device stream
    telemetry, so the host can monitor the arm (and the supervisor can arm) without moving it."""
    from exoarm.core.config import load_config
    from exoarm.core.clock import WallClock
    from exoarm.safety.states import SafetyState
    from exoarm.system import ExoArmSystem
    from exoarm.transport.links import UdpTransport
    dev = FakeServoDevice(q0=kin.spec.home)
    port = dev.serve_udp()
    try:
        clk = WallClock()
        boot = ExoArmSystem(load_config(), clock=clk)          # supervisor only provides a verifier here
        t = UdpTransport("127.0.0.1", port, boot.sup.verifier, actuation_enabled=False)
        s = ExoArmSystem(load_config(), clock=clk, transport=t)
        t.verifier = s.sup.verifier
        t_end = time.monotonic() + 1.0
        while time.monotonic() < t_end:
            s.step()
            time.sleep(0.01)
        assert dev.rx_heartbeat >= 3 and dev.rx_ok == 0 and dev.rx_kinds == {}
        assert s.telemetry is not None and t.stats.telemetry_frames > 10
        assert s.sup.arm() and s.sup.activate()
        q0 = dev.q.copy()
        s.manual(__import__("exoarm.core.types", fromlist=["RobotCommand"]).RobotCommand.MOVE_LEFT)
        t_end = time.monotonic() + 0.8
        while time.monotonic() < t_end:
            s.step()
            time.sleep(0.01)
        assert t.stats.refused_actuation_disabled > 0
        assert np.allclose(dev.q, q0)                         # the device never moved
        assert s.sup.state in (SafetyState.ACTIVE, SafetyState.FAULT)
    finally:
        dev.stop()
