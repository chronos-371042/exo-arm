"""Integration: one control loop wiring SIGNAL -> DECODER -> SAFETY -> AUTONOMY ->
TRANSPORT/SIM -> FEEDBACK.

Control cycle (default 100 Hz):
  1. telemetry  -> supervisor anomaly checks, feedback
  2. BCI        -> decoder estimates -> supervisor.gate_intent (confidence, quality,
                   persistence, manual priority) -> mapper -> planner -> executor.submit
                   (supervisor.authorize_plan)
  3. manual     -> same planner path with CommandSource.MANUAL (priority)
  4. supervisor.tick (watchdogs, timeouts)
  5. executor.tick -> supervisor.authorize per setpoint -> transport.send
  6. simulator physics step (simulation only)
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from exoarm.autonomy.executor import MotionExecutor
from exoarm.autonomy.planner import SharedAutonomyPlanner
from exoarm.core.clock import VirtualClock
from exoarm.core.config import load_config
from exoarm.core.types import CommandSource, Intent, RobotCommand
from exoarm.decoder.mapping import IntentMapper
from exoarm.feedback.bus import FeedbackBus, RecorderSink
from exoarm.feedback.sensors import SimFingerTouch
from exoarm.kinematics.arm import ArmKinematics, ArmSpec
from exoarm.safety.states import SafetyState
from exoarm.safety.stop_input import StopBus
from exoarm.safety.supervisor import SafetyConfig, SafetySupervisor
from exoarm.simulator.sim import ArmSimulator
from exoarm.transport.base import SimTransport


@dataclass
class LoopMetrics:
    intents: list = field(default_factory=list)            # IntentEstimate
    confirmed: list = field(default_factory=list)          # (t, Intent)
    commands: list = field(default_factory=list)           # (t, RobotCommand, source, accepted)
    control_latency: list = field(default_factory=list)    # confirmed intent -> first motion command (s)
    onset_latency: list = field(default_factory=list)      # confirmed intent -> measured joint motion (s)
    tracking_err_deg: list = field(default_factory=list)   # |q_cmd - q_meas| during motion
    ee_err_m: list = field(default_factory=list)
    loop_time_s: list = field(default_factory=list)
    stops: list = field(default_factory=list)              # dicts with stop response times


class ExoArmSystem:
    def __init__(self, cfg: dict | None = None, clock: Callable[[], float] | None = None,
                 control_dt: float = 0.01, sim: ArmSimulator | None = None, transport=None,
                 feedback: FeedbackBus | None = None):
        self.cfg = cfg or load_config()
        self.clock = clock or VirtualClock()
        self.virtual = isinstance(self.clock, VirtualClock)
        self.dt = control_dt
        self.spec = ArmSpec.from_config(self.cfg)
        self.kin = ArmKinematics(self.spec)
        self.sup = SafetySupervisor(self.kin, SafetyConfig.from_dict(self.cfg.get("safety")), self.clock, control_dt)
        self.feedback = feedback or FeedbackBus(self.clock)
        self.recorder = self.feedback.add(RecorderSink())
        self.sim = sim
        if transport is None:
            self.sim = sim or ArmSimulator(self.spec, verifier=self.sup.verifier)
            self.sim.verifier = self.sup.verifier
            transport = SimTransport(self.sim, self.sup.verifier, self.clock)
        self.transport = transport
        self.transport.connect()
        a = self.cfg.get("autonomy", {})
        self.planner = SharedAutonomyPlanner(self.kin, a.get("step_m", 0.03), a.get("assist_alpha_max", 0.7),
                                             a.get("goal_confidence_min", 0.6))
        self.executor = MotionExecutor(self.sup, self.transport, self.feedback)
        self.mapper = IntentMapper()
        self.stops = StopBus(self.sup)
        self.stop_key = self.stops.add("keyboard")
        self.decoder = None
        self.manual_queue: collections.deque = collections.deque()
        self.metrics = LoopMetrics()
        self.telemetry = None
        self._pending_latency: list[tuple[float, bool, bool]] = []
        self._quality_bad_since: float | None = None
        self._last_state = self.sup.state
        self._last_grasp = None
        self._stop_probe: dict | None = None
        self.touch = SimFingerTouch(self.sim) if self.sim is not None else None
        self.sup.sm.listeners.append(lambda tr: self.feedback.publish(
            "fault" if tr.dst is SafetyState.FAULT else "estop" if tr.dst is SafetyState.ESTOP else "state",
            {"from": tr.src.value, "to": tr.dst.value, "reason": tr.reason}))

    # ------------------------------------------------------------- wiring
    def attach_decoder(self, decoder) -> None:
        self.decoder = decoder
        self.sup.enable_bci_watchdogs(True)

    def manual(self, cmd: RobotCommand) -> None:
        self.manual_queue.append(cmd)

    def press_stop(self) -> None:
        self._stop_probe = {"t_press": self.clock(), "t_cmd_zero": None, "t_still": None}
        self.stop_key.press()

    # --------------------------------------------------------------- cycle
    def _reference_q(self) -> np.ndarray:
        if self.executor.last_cmd is not None:
            return np.asarray(self.executor.last_cmd.q, float)
        return np.asarray(self.telemetry.joint.q, float)

    def _plan_and_submit(self, cmd: RobotCommand, source: CommandSource, intent: Intent | None) -> bool:
        if self.telemetry is None or cmd in (RobotCommand.IDLE, RobotCommand.HOLD):
            return False
        if cmd is RobotCommand.STOP:
            self.press_stop()
            return False
        tel = self.telemetry
        q0 = self._reference_q()
        grip0 = self.executor.last_cmd.gripper if self.executor.last_cmd is not None else tel.joint.gripper
        objs = tel.extra.get("objects")
        cands = self.planner.candidates(cmd, q0, grip0, objs, tel.holding_object)
        plan = self.planner.best_plan(cands, q0, grip0)
        accepted = False
        if plan is not None:
            accepted, _ = self.executor.submit(plan, source, intent)
        self.metrics.commands.append((self.clock(), cmd, source, accepted))
        return accepted

    def step(self) -> None:
        t = self.clock()
        import time as _t
        w0 = _t.perf_counter()
        # 1 telemetry (+ host heartbeat to physical devices; carries no motion)
        self.transport.maybe_heartbeat(t)
        tel = self.transport.poll_telemetry()
        if tel is not None:
            self.telemetry = tel
            self.sup.observe_telemetry(tel.joint)
            self._publish_telemetry(tel)
        # 2 BCI
        if self.decoder is not None:
            n_before = self.decoder.source.health.samples_received
            ests = self.decoder.poll()
            if self.decoder.source.health.samples_received > n_before:
                self.sup.heartbeat("signal")
            for est in ests:
                self.metrics.intents.append(est)
                self.feedback.publish("intent", {"intent": est.intent.value, "confidence": est.confidence,
                                                 "quality": est.quality, "reason": est.reject_reason})
                self._quality_policy(est)
                confirmed = self.sup.gate_intent(est)
                if confirmed is None or confirmed is Intent.REST:
                    continue
                self.metrics.confirmed.append((t, confirmed))
                cmd = self.mapper.map(est)
                if cmd is not None and not self.executor.busy:
                    if self._plan_and_submit(cmd, CommandSource.BCI, confirmed):
                        self._pending_latency.append((t, False, False))
        # 3 manual (priority)
        while self.manual_queue:
            cmd = self.manual_queue.popleft()
            self.sup.manual_input()
            if self.executor.busy and self.executor.source is not CommandSource.MANUAL:
                self.executor.cancel("manual override")
            if not self.executor.busy:
                self._plan_and_submit(cmd, CommandSource.MANUAL, None)
        # 4 supervision
        self.sup.tick()
        if self.sup.state is not SafetyState.ACTIVE and self.executor.busy:
            self.executor.cancel(f"state {self.sup.state.value}")
        # 5 execution
        self.executor.tick()
        self._latency_probe()
        self._stop_probe_update()
        if self.sup.state is not self._last_state:
            self._last_state = self.sup.state
        # 6 physics
        if self.sim is not None:
            self.sim.step_for(self.dt)
        if self.virtual:
            self.clock.advance(self.dt)
        self.metrics.loop_time_s.append(_t.perf_counter() - w0)

    def run(self, seconds: float, on_step: Callable[["ExoArmSystem"], None] | None = None) -> None:
        n = int(round(seconds / self.dt))
        for _ in range(n):
            if on_step:
                on_step(self)
            self.step()

    # ---------------------------------------------------------- policies
    def _quality_policy(self, est) -> None:
        """Signal quality loss => stop current BCI motion; persistent loss => READY (no auto-resume)."""
        bad = est.rejected and est.reject_reason and (est.reject_reason.startswith("quality")
                                                      or est.reject_reason.startswith("stream"))
        t = self.clock()
        if bad:
            if self.executor.busy and self.executor.source is CommandSource.BCI:
                self.executor.cancel("signal quality: " + est.reject_reason)
            self._quality_bad_since = self._quality_bad_since or t
            if t - self._quality_bad_since > 2.0 and self.sup.state is SafetyState.ACTIVE:
                self.sup.pause("signal quality degraded > 2 s", actor="system")
        else:
            self._quality_bad_since = None

    # ---------------------------------------------------------- metrics
    def _publish_telemetry(self, tel) -> None:
        self.feedback.publish("joint_state", {"q": tel.joint.q, "gripper": tel.joint.gripper,
                                              "ee": tel.ee_pos if tel.ee_pos is not None else np.zeros(3),
                                              "state": self.sup.state.value})
        if tel.holding_object != self._last_grasp:
            self.feedback.publish("grasp", {"holding": tel.holding_object})
            self._last_grasp = tel.holding_object
        if self.touch is not None and tel.grasp_contact:
            self.feedback.publish("contact_force", {"force": float(self.touch.read().values.mean())})
        cmd = self.executor.last_cmd
        if cmd is not None and cmd.kind == "motion" and np.all(np.isfinite(tel.joint.q)):
            self.metrics.tracking_err_deg.append(float(np.degrees(np.max(np.abs(np.asarray(cmd.q) - tel.joint.q)))))
            if tel.ee_pos is not None:
                self.metrics.ee_err_m.append(float(np.linalg.norm(self.kin.fk(cmd.q) - tel.ee_pos)))

    def _latency_probe(self) -> None:
        t = self.clock()
        keep = []
        for (t0, got_cmd, got_motion) in self._pending_latency:
            c = self.executor.last_cmd
            if not got_cmd and c is not None and c.kind == "motion" and c.t >= t0:
                self.metrics.control_latency.append(t - t0)
                got_cmd = True
            if got_cmd and not got_motion and self.telemetry is not None \
                    and np.max(np.abs(self.telemetry.joint.qd)) > np.radians(2.0):
                self.metrics.onset_latency.append(t - t0)
                got_motion = True
            if not got_motion and t - t0 < 3.0:
                keep.append((t0, got_cmd, got_motion))
        self._pending_latency = keep

    def _stop_probe_update(self) -> None:
        p = self._stop_probe
        if p is None:
            return
        t = self.clock()
        c = self.executor.last_cmd
        if p["t_cmd_zero"] is None and c is not None and c.kind in ("stop", "hold") and c.t >= p["t_press"]:
            p.setdefault("t_first_stop_cmd", t - p["t_press"])
            if np.max(np.abs(c.qd)) < 1e-6:
                p["t_cmd_zero"] = t - p["t_press"]
        if p["t_still"] is None and self.telemetry is not None and c is not None and c.t >= p["t_press"] \
                and np.max(np.abs(self.telemetry.joint.qd)) < np.radians(1.0) and p["t_cmd_zero"] is not None:
            p["t_still"] = t - p["t_press"]
            self.metrics.stops.append(dict(p))
            self._stop_probe = None
