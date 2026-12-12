"""Closed-loop integration and deliberate fault injection (synthetic BCI + MuJoCo).

These tests verify the *software* chain and the safety reactions. The decoder is
calibrated on SYNTHETIC signals; nothing here says anything about real EEG.
"""
import numpy as np
import pytest

from exoarm.core.types import CommandSource, Intent, RobotCommand as RC
from exoarm.decoder.online import DecoderConfig, OnlineDecoder
from exoarm.safety.states import SafetyState
from exoarm.signal.synthetic import SyntheticConfig, SyntheticMISource
from exoarm.system import ExoArmSystem
from exoarm.transport.base import FaultInjectingTransport, SimTransport


def bci_system(profile, schedule, **src_kw):
    """Synthetic "user" whose imagery produces a consistent ERD (erd_variability=0) so that
    these tests exercise the control chain rather than trial-to-trial luck."""
    s = ExoArmSystem()
    src_kw.setdefault("erd_variability", 0.0)
    src = SyntheticMISource(SyntheticConfig(seed=7, **src_kw), schedule=schedule, clock=s.clock)
    src.start()
    s.attach_decoder(OnlineDecoder(profile, src, DecoderConfig(confidence_threshold=0.6, margin_threshold=0.1)))
    s.run(3.0)                       # filters settle, heartbeats flow
    assert s.sup.arm() and s.sup.activate(), s.sup.events
    return s, src


def schedule(segments):
    def f(t):
        for t0, t1, it in segments:
            if t0 <= t < t1:
                return it
        return Intent.REST
    return f


def test_bci_closed_loop_moves_in_intended_direction(synthetic_profile):
    s, src = bci_system(synthetic_profile, schedule([(8, 20, Intent.RIGHT_HAND), (26, 38, Intent.LEFT_HAND)]))
    s.planner.goals.set_goals({})
    y = []
    s.run(5.0)
    rest_cmds = [c for t, c, src_, ok in s.metrics.commands if ok]
    y.append(s.telemetry.ee_pos[1])
    s.run(15.0)                       # right-hand imagery -> MOVE_RIGHT (-y)
    y.append(s.telemetry.ee_pos[1])
    s.run(18.0)                       # left-hand imagery -> MOVE_LEFT (+y)
    y.append(s.telemetry.ee_pos[1])
    assert rest_cmds == []            # nothing moved during initial rest
    assert y[1] < y[0] - 0.03
    assert y[2] > y[1] + 0.03
    assert s.metrics.control_latency and max(s.metrics.control_latency) < 0.05
    assert all(e.origin.value == "synthetic" for e in s.metrics.intents)


def test_emg_artifact_cancels_bci_motion(synthetic_profile):
    s, src = bci_system(synthetic_profile, schedule([(0, 1e9, Intent.RIGHT_HAND)]))
    for _ in range(400):
        s.step()
        if s.executor.busy:
            break
    assert s.executor.busy
    src.gen.inject("emg", 3.0)
    s.run(1.5)
    assert any("signal quality" in str(e.data.get("reason", "")) for e in s.recorder.of("motion_cancelled"))
    n_cmd = len(s.metrics.commands)
    s.run(1.0)
    assert len([c for c in s.metrics.commands[n_cmd:] if c[3]]) == 0       # no new motion during artefact


def test_signal_loss_stops_and_requires_operator(synthetic_profile):
    s, src = bci_system(synthetic_profile, schedule([(0, 1e9, Intent.LEFT_HAND)]))
    s.run(3.0)
    src.paused = True                 # electrode cable / radio lost
    s.run(2.0)
    assert s.sup.state is SafetyState.READY
    src.paused = False
    s.run(5.0)
    assert s.sup.state is SafetyState.READY          # no automatic restart
    assert not s.executor.busy


def test_manual_override_preempts_bci(synthetic_profile):
    s, src = bci_system(synthetic_profile, schedule([(0, 1e9, Intent.RIGHT_HAND)]))
    for _ in range(600):
        s.step()
        if s.executor.busy and s.executor.source is CommandSource.BCI:
            break
    s.manual(RC.MOVE_UP)
    s.step()
    assert s.executor.source is CommandSource.MANUAL
    n = len(s.metrics.commands)
    s.run(1.5)
    assert all(src_ is not CommandSource.BCI for _, _, src_, ok in s.metrics.commands[n:] if ok)


def moving_system():
    s = ExoArmSystem()
    s.run(0.05)
    s.sup.arm(); s.sup.activate()
    s.manual(RC.MOVE_RIGHT)
    s.run(0.25)
    assert s.executor.busy
    return s


def test_estop_response_time():
    s = moving_system()
    speed0 = np.max(np.abs(s.telemetry.joint.qd))
    assert speed0 > np.radians(5)
    s.press_stop()
    s.run(1.0)
    assert s.sup.state is SafetyState.ESTOP
    st = s.metrics.stops[-1]
    assert st["t_first_stop_cmd"] <= 0.011           # next control cycle
    assert st["t_still"] < 0.4
    s.manual(RC.MOVE_LEFT)
    s.run(0.5)
    assert not s.executor.busy                        # nothing executes in ESTOP


@pytest.mark.parametrize("fault,reason", [
    ("stuck_joint", "tracking error"), ("weak_motor", "tracking error"), ("encoder_nan", "non-finite"),
    ("telemetry_drop", "communication timeout"), ("encoder_offset", "tracking error")])
def test_injected_robot_faults_latch_fault_state(fault, reason):
    s = moving_system()
    kw = {"weak_motor": {"joint": 1, "scale": 0.02}, "stuck_joint": {"joint": 0},
          "encoder_offset": {"joint": 0, "offset": np.radians(40)}}.get(fault, {})
    s.sim.inject(fault, **kw)
    for _ in range(4):                # keep commanding motion so a stuck joint accumulates error
        s.manual(RC.MOVE_RIGHT)
        s.run(0.6)
    assert s.sup.state is SafetyState.FAULT, (fault, s.sup.events)
    assert any(reason in r for r in s.sup.fault_reasons), s.sup.fault_reasons
    assert not s.executor.busy
    s.sim.inject("clear")
    s.run(1.0)
    assert s.sup.state is SafetyState.FAULT           # cause cleared, still latched
    assert s.sup.reset() and s.sup.state is SafetyState.DISARMED


def test_transport_delay_beyond_expiry_is_safe():
    s = ExoArmSystem()
    inner = s.transport
    s.transport = FaultInjectingTransport(inner, delay_s=0.6)      # > command_timeout (0.5 s)
    s.executor.transport = s.transport
    s.run(0.05)
    s.sup.arm(); s.sup.activate()
    s.manual(RC.MOVE_LEFT)
    s.run(2.0)
    # every delayed command arrives expired and is refused by the actuator side
    assert s.sim.accepted_commands == 0 or inner.stats.refused_unverified > 0
    assert s.sim.telemetry().extra["cmd_timed_out"] or s.sim.accepted_commands == 0


def test_packet_loss_does_not_cause_unsafe_motion():
    s = ExoArmSystem()
    s.transport = FaultInjectingTransport(s.transport, drop_prob=0.3, seed=1)
    s.executor.transport = s.transport
    s.run(0.05)
    s.sup.arm(); s.sup.activate()
    for c in (RC.MOVE_LEFT, RC.EXTEND):
        s.manual(c)
        s.run(1.2)
    assert s.sup.state is SafetyState.ACTIVE
    assert np.percentile(s.metrics.tracking_err_deg, 99) < 8.0


def test_limit_violating_request_is_refused_not_clamped():
    s = ExoArmSystem()
    s.run(0.05)
    s.sup.arm(); s.sup.activate()
    for _ in range(30):               # walk into the workspace boundary
        s.manual(RC.EXTEND)
        s.run(0.6)
    q = s.telemetry.joint.q
    assert s.kin.within_limits(q)
    assert np.linalg.norm(s.telemetry.ee_pos[:2]) < s.kin.reach_envelope()["max_reach"]
    assert s.sup.state is SafetyState.ACTIVE
