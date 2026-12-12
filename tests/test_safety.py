import dataclasses

import numpy as np
import pytest

from exoarm.core.clock import VirtualClock
from exoarm.core.types import CommandSource, Intent, IntentEstimate, JointState, SignalOrigin
from exoarm.decoder.mapping import IntentMapper
from exoarm.safety.states import SafetyState, StateMachine
from exoarm.safety.stop_input import StopBus
from exoarm.safety.supervisor import MotionRequest, SafetyConfig, SafetySupervisor


def make(kin, **kw):
    clk = VirtualClock()
    sup = SafetySupervisor(kin, SafetyConfig(**kw), clk, control_dt=0.01)
    return sup, clk


def feed(sup, kin, q=None, qd=None):
    q = kin.spec.home if q is None else q
    sup.observe_telemetry(JointState(np.asarray(q, float), np.zeros(3) if qd is None else qd, 1.0, sup.clock()))


def active(kin, **kw):
    sup, clk = make(kin, **kw)
    feed(sup, kin)
    assert sup.arm() and sup.activate()
    return sup, clk


def est(intent, conf=0.9, quality=1.0, t=0.0, rejected=False):
    return IntentEstimate(Intent.REJECT if rejected else intent, conf, {}, quality, t, t, 0.01,
                          SignalOrigin.SYNTHETIC, "x" if rejected else None)


def test_boot_state_is_disarmed(kin):
    sup, _ = make(kin)
    assert sup.state is SafetyState.DISARMED


def test_arm_requires_telemetry(kin):
    sup, _ = make(kin)
    assert not sup.arm()                       # no telemetry yet
    feed(sup, kin)
    assert sup.arm()


def test_invalid_transitions_refused():
    sm = StateMachine(VirtualClock())
    assert not sm.request(SafetyState.ACTIVE, "operator", "skip READY")
    assert sm.request(SafetyState.FAULT, "system", "x")
    for dst in (SafetyState.READY, SafetyState.ACTIVE):
        assert not sm.request(dst, "operator", "no direct resume from FAULT")
    assert not sm.request(SafetyState.DISARMED, "system", "auto-reset not allowed")
    assert sm.request(SafetyState.DISARMED, "operator", "reset")


def test_no_motion_unless_active(kin):
    sup, _ = make(kin)
    feed(sup, kin)
    sup.arm()
    d = sup.authorize(MotionRequest(kin.spec.home, np.zeros(3), 1.0, CommandSource.MANUAL))
    assert not d.allowed and "state READY" in d.reasons


def test_intent_persistence_and_thresholds(kin):
    sup, clk = active(kin, persistence_required=3)
    assert sup.gate_intent(est(Intent.LEFT_HAND, t=0.0)) is None
    assert sup.gate_intent(est(Intent.LEFT_HAND, t=0.25)) is None
    assert sup.gate_intent(est(Intent.LEFT_HAND, t=0.5)) is Intent.LEFT_HAND
    # a low-confidence or bad-quality estimate breaks the chain
    assert sup.gate_intent(est(Intent.LEFT_HAND, conf=0.5, t=0.75)) is None
    assert sup.gate_intent(est(Intent.LEFT_HAND, t=1.0)) is None
    assert sup.gate_intent(est(Intent.LEFT_HAND, quality=0.2, t=1.25)) is None
    assert sup.gate_intent(est(Intent.LEFT_HAND, t=1.5, rejected=True)) is None
    # alternating intents never confirm
    for k in range(10):
        assert sup.gate_intent(est(Intent.LEFT_HAND if k % 2 else Intent.RIGHT_HAND, t=2 + k * 0.25)) is None


def test_persistence_window(kin):
    sup, _ = active(kin, persistence_required=3, persistence_window_s=1.0)
    for t in (0.0, 0.6, 1.2):        # spread over 1.2 s: never 3 inside 1 s
        assert sup.gate_intent(est(Intent.RIGHT_HAND, t=t)) is None


def test_stop_never_mapped_from_eeg():
    with pytest.raises(ValueError):
        IntentMapper({"m": {"left_hand": "STOP"}}, mode="m")
    m = IntentMapper()
    for mode in m.modes:
        assert "STOP" not in [c.value for c in m.modes[mode].values()]


def test_estop_latched_until_released_and_reset(kin):
    sup, clk = active(kin)
    bus = StopBus(sup)
    key = bus.add("keyboard")
    key.press()
    assert sup.state is SafetyState.ESTOP
    feed(sup, kin)
    assert not sup.reset()                       # input still engaged
    key.release()
    assert sup.state is SafetyState.ESTOP        # releasing does not resume
    assert sup.reset() and sup.state is SafetyState.DISARMED
    assert not sup.activate()                    # still needs arm + activate


def test_estop_outranks_fault(kin):
    sup, _ = active(kin)
    sup.estop()
    sup.fault("late fault")
    assert sup.state is SafetyState.ESTOP


def test_watchdog_communication_timeout_faults(kin):
    sup, clk = active(kin, telemetry_timeout_s=0.2)
    clk.advance(0.1); feed(sup, kin); sup.tick()
    assert sup.state is SafetyState.ACTIVE
    clk.advance(0.25); sup.tick()
    assert sup.state is SafetyState.FAULT
    assert "communication timeout" in sup.fault_reasons[0]
    clk.advance(1.0); feed(sup, kin); sup.tick()
    assert sup.state is SafetyState.FAULT        # no automatic recovery
    assert sup.reset() and sup.state is SafetyState.DISARMED


def test_bci_watchdog_timeout_from_active(kin):
    sup, clk = make(kin)
    sup.enable_bci_watchdogs(True)
    feed(sup, kin); sup.heartbeat("signal"); sup.heartbeat("decoder")
    assert sup.arm() and sup.activate()
    clk.advance(0.5); feed(sup, kin); sup.heartbeat("decoder"); sup.tick()
    assert sup.state is SafetyState.ACTIVE
    clk.advance(0.5); feed(sup, kin); sup.heartbeat("decoder"); sup.tick()
    assert sup.state is SafetyState.READY        # signal silent for 1.0 s > 0.75 s
    for _ in range(20):
        clk.advance(0.05); feed(sup, kin); sup.heartbeat("signal"); sup.heartbeat("decoder"); sup.tick()
    assert sup.state is SafetyState.READY        # signal back, but no auto-restart


def test_limits_and_geometry_checks(kin):
    sup, clk = active(kin)
    q = kin.spec.home.copy()
    bad = {
        "joint limit": q + np.array([0, 0, -1.0]) * 0 + np.array([0, np.radians(200), 0]),
        "velocity limit": None,
        "self-collision": np.array([0.0, 1.5, -2.5]),
        "non-finite command": np.array([np.nan, 0, 0]),
    }
    d = sup.authorize(MotionRequest(bad["joint limit"], np.zeros(3), 1.0, CommandSource.MANUAL))
    assert not d.allowed and "joint limit" in d.reasons
    d = sup.authorize(MotionRequest(q, kin.spec.vmax * 2, 1.0, CommandSource.MANUAL))
    assert not d.allowed and "velocity limit" in d.reasons
    d = sup.authorize(MotionRequest(bad["self-collision"], np.zeros(3), 1.0, CommandSource.MANUAL))
    assert not d.allowed
    d = sup.authorize(MotionRequest(bad["non-finite command"], np.zeros(3), 1.0, CommandSource.MANUAL))
    assert not d.allowed and "non-finite command" in d.reasons
    # a jump larger than vmax*dt from the last command is refused
    ok = sup.authorize(MotionRequest(q, np.zeros(3), 1.0, CommandSource.MANUAL))
    assert ok.allowed
    clk.advance(0.01)
    d = sup.authorize(MotionRequest(q + np.array([0.2, 0, 0]), np.zeros(3), 1.0, CommandSource.MANUAL))
    assert not d.allowed and "step exceeds velocity limit" in d.reasons


def test_autonomy_cannot_bypass_supervisor(kin):
    sup, clk = active(kin)
    # without a plan grant, non-manual motion is refused
    d = sup.authorize(MotionRequest(kin.spec.home, np.zeros(3), 1.0, CommandSource.AUTONOMY))
    assert not d.allowed and "no valid plan grant" in d.reasons
    # forged / tampered / replayed commands are rejected by the verifier
    pid, _ = sup.authorize_plan(np.array([kin.spec.home]), CommandSource.AUTONOMY, None, 1.0)
    good = sup.authorize(MotionRequest(kin.spec.home, np.zeros(3), 1.0, CommandSource.AUTONOMY, pid)).command
    tampered = dataclasses.replace(good, q=(1.0, 0.0, 0.0))
    assert not sup.verifier.verify(tampered)
    forged = dataclasses.replace(good, seq=good.seq + 100, mac=b"\x00" * 32)
    assert not sup.verifier.verify(forged)
    assert sup.verifier.verify(good)
    assert not sup.verifier.verify(good)          # replay


def test_plan_refused_outside_limits(kin):
    sup, _ = active(kin)
    path = np.array([kin.spec.home, kin.spec.home + [0, 0, -2.0]])
    pid, reasons = sup.authorize_plan(path, CommandSource.BCI, Intent.LEFT_HAND, 1.0)
    assert pid is None and reasons


def test_manual_override_priority(kin):
    sup, clk = active(kin, manual_override_hold_s=2.0)
    pid, _ = sup.authorize_plan(np.array([kin.spec.home]), CommandSource.BCI, Intent.LEFT_HAND, 1.0)
    sup.manual_input()
    d = sup.authorize(MotionRequest(kin.spec.home, np.zeros(3), 1.0, CommandSource.BCI, pid))
    assert not d.allowed and "manual override active" in d.reasons
    assert sup.gate_intent(est(Intent.LEFT_HAND)) is None
    assert sup.authorize(MotionRequest(kin.spec.home, np.zeros(3), 1.0, CommandSource.MANUAL)).allowed


@pytest.mark.parametrize("fault,expect", [
    ("nan", "non-finite"), ("spike", "velocity spike"), ("limit", "hard limit"), ("tracking", "tracking error")])
def test_anomalies_fault(kin, fault, expect):
    sup, clk = active(kin)
    q = kin.spec.home.copy()
    sup.authorize(MotionRequest(q, np.zeros(3), 1.0, CommandSource.MANUAL))
    if fault == "nan":
        feed(sup, kin, q=[np.nan, 0, 0])
    elif fault == "spike":
        feed(sup, kin, qd=np.radians([500, 0, 0]))
    elif fault == "limit":
        feed(sup, kin, q=q + [0, np.radians(80), 0])
    else:
        for _ in range(40):
            clk.advance(0.01)
            feed(sup, kin, q=q + [0, 0, np.radians(25)])
    assert sup.state is SafetyState.FAULT
    assert any(expect in r for r in sup.fault_reasons)


def test_hold_command_decelerates_to_zero(kin):
    sup, clk = active(kin)
    q = kin.spec.home.copy()
    vk = np.zeros(3)
    for k in range(40):           # accelerate a motion stream at 150 deg/s^2 up to 60 deg/s
        clk.advance(0.01)
        vk = np.minimum(vk + np.radians([150, 0, 0]) * 0.01, np.radians([60, 0, 0]))
        q = q + vk * 0.01
        assert sup.authorize(MotionRequest(q, vk, 1.0, CommandSource.MANUAL)).allowed
    sup.estop()
    speeds = []
    for _ in range(100):
        clk.advance(0.01)
        c = sup.hold_command()
        speeds.append(np.max(np.abs(c.qd)))
    assert speeds[0] > 0 and speeds[-1] == 0.0
    assert np.all(np.diff(speeds) <= 1e-12)        # monotone deceleration


def test_stall_detector_faults_when_command_moves_but_joint_does_not(kin):
    from types import SimpleNamespace
    from exoarm.core.clock import VirtualClock
    from exoarm.core.types import JointState
    from exoarm.safety.states import SafetyState
    from exoarm.safety.supervisor import SafetyConfig, SafetySupervisor
    clk = VirtualClock()
    sup = SafetySupervisor(kin, SafetyConfig(require_bci_watchdogs=False), clk, 0.01)
    q0 = np.radians([0.0, 75.0, -125.0])
    sup.observe_telemetry(JointState(q0, np.zeros(3), 1.0, clk()))
    assert sup.arm() and sup.activate()
    # a normal ramp that the joint follows never trips the detector
    q = q0.copy()
    for k in range(200):
        clk.advance(0.01)
        q = q + np.radians([0.1, 0, 0])                                # 10 deg/s on joint 0
        sup._last_cmd = SimpleNamespace(q=q.copy(), gripper=1.0)
        sup.observe_telemetry(JointState(q - np.radians([0.5, 0, 0]), np.zeros(3), 1.0, clk()))
    assert sup.state is SafetyState.ACTIVE, sup.fault_reasons
    # the joint stops following: fault after ~6 deg of commanded travel
    q_stuck = q.copy()
    for k in range(100):
        clk.advance(0.01)
        q = q + np.radians([0.1, 0, 0])
        sup._last_cmd = SimpleNamespace(q=q.copy(), gripper=1.0)
        sup.observe_telemetry(JointState(q_stuck, np.zeros(3), 1.0, clk()))
        if sup.state is SafetyState.FAULT:
            break
    assert sup.state is SafetyState.FAULT
    assert "stalled" in sup.fault_reasons[-1]
    assert 5.5 <= k * 0.1 <= 7.5
