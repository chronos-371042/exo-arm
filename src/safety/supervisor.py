"""SafetySupervisor — the only component allowed to create actuator commands.

Every motion request (BCI-derived, manual, or autonomous) passes through
`authorize`. Approved commands are `SafeCommand`s carrying an HMAC tag made with
a per-process secret held by the supervisor; transports/actuators accept only
commands that `CommandVerifier.verify` accepts. Autonomy therefore cannot reach
the actuators without the supervisor's checks.

Checks implemented here:
  intent gating      confidence threshold, signal-quality minimum, persistence
                     (N consecutive identical intents within a time window)
  manual priority    manual input suppresses BCI/autonomy for a hold period
  watchdogs          signal, decoder, telemetry (communication) timeouts
  limits             joint position (with margin), velocity, acceleration
  geometry           self-collision / table collision via kinematics
  anomaly            NaN, tracking error, velocity spikes, limit breach -> FAULT
  stop               independent stop input -> ESTOP (latched), controlled stop
  no auto-restart    FAULT/ESTOP need operator reset; degraded stop -> READY,
                     resuming requires the operator to re-activate
"""
from __future__ import annotations

import hashlib
import hmac
import itertools
import os
import struct
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from exoarm.core.types import CommandSource, Intent, IntentEstimate, JointState, now
from exoarm.kinematics.arm import ArmKinematics
from exoarm.kinematics.trajectory import SetpointLimiter
from exoarm.safety.states import SafetyState, StateMachine


@dataclass(frozen=True)
class SafeCommand:
    seq: int
    t: float
    q: tuple[float, ...]
    qd: tuple[float, ...]
    gripper: float              # 0 closed .. 1 open
    source: str
    kind: str                   # "motion" | "hold" | "stop"
    expires: float
    mac: bytes = b""

    def payload(self) -> bytes:
        return struct.pack(f"<qd{len(self.q)}d{len(self.qd)}dd", self.seq, self.t, *self.q, *self.qd,
                           self.gripper) + self.source.encode() + self.kind.encode() + struct.pack("<d", self.expires)


class CommandVerifier:
    """Handed to transports. Can verify, cannot sign."""

    def __init__(self, key: bytes):
        self.__key = key
        self._last_seq = -1

    def verify(self, cmd: SafeCommand, now_t: float | None = None) -> bool:
        good = hmac.compare_digest(cmd.mac, hmac.new(self.__key, cmd.payload(), hashlib.sha256).digest())
        if not good or cmd.seq <= self._last_seq:
            return False            # forged, tampered or replayed
        if now_t is not None and now_t > cmd.expires:
            return False
        self._last_seq = cmd.seq
        return True


@dataclass
class MotionRequest:
    q: np.ndarray
    qd: np.ndarray
    gripper: float
    source: CommandSource
    plan_id: int | None = None      # autonomy/BCI motions must reference an authorised plan
    label: str = ""


@dataclass
class Decision:
    allowed: bool
    command: SafeCommand | None
    reasons: list[str] = field(default_factory=list)


@dataclass
class PlanGrant:
    plan_id: int
    t_granted: float
    ttl: float
    source: CommandSource
    intent: Intent | None
    q_path: np.ndarray


@dataclass
class SafetyConfig:
    confidence_threshold: float = 0.70
    persistence_required: int = 3
    persistence_window_s: float = 1.5
    quality_min: float = 0.6
    signal_timeout_s: float = 0.75
    decoder_timeout_s: float = 0.75
    telemetry_timeout_s: float = 0.2
    command_timeout_s: float = 0.5
    joint_margin_deg: float = 3.0
    velocity_scale: float = 1.0
    acceleration_scale: float = 1.0
    tracking_error_max_deg: float = 15.0
    tracking_error_persist_s: float = 0.25
    velocity_spike_deg_s: float = 400.0
    stall_command_deg: float = 6.0          # commanded travel without measured motion => stall
    stall_motion_deg: float = 0.5           # measured travel that counts as "the joint moves"
    decel_deg_s2: float = 600.0
    manual_override_hold_s: float = 2.0
    plan_ttl_s: float = 8.0
    velocity_tolerance: float = 1.10        # numeric slack on per-step velocity checks
    require_bci_watchdogs: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> "SafetyConfig":
        d = dict(d or {})
        flat = {}
        flat.update({k: v for k, v in d.items() if not isinstance(v, dict)})
        p = d.get("persistence", {})
        flat.update({"persistence_required": p.get("required", cls.persistence_required),
                     "persistence_window_s": p.get("window_s", cls.persistence_window_s)})
        for k, v in d.get("watchdog", {}).items():
            flat[k] = v
        for k, v in d.get("limits", {}).items():
            flat[k] = v
        for k, v in d.get("anomaly", {}).items():
            if k != "nan_is_fault":
                flat[k] = v
        if "decel_deg_s2" in d.get("stop", {}):
            flat["decel_deg_s2"] = d["stop"]["decel_deg_s2"]
        return cls(**{k: v for k, v in flat.items() if k in cls.__dataclass_fields__})


class SafetySupervisor:
    def __init__(self, kin: ArmKinematics, cfg: SafetyConfig | None = None,
                 clock: Callable[[], float] = now, control_dt: float = 0.01):
        self.kin = kin
        self.cfg = cfg or SafetyConfig()
        self.clock = clock
        self.dt = control_dt
        self.sm = StateMachine(clock)
        self.__key = os.urandom(32)
        self.verifier = CommandVerifier(self.__key)
        self._seq = itertools.count(1)
        self._plan_ids = itertools.count(1)
        self.events: list[tuple[float, str, str]] = []
        self.heartbeats: dict[str, float] = {}
        self.required_watchdogs: set[str] = {"telemetry"}
        self._intent_hist: list[IntentEstimate] = []
        self._last_manual: float | None = None
        self._last_cmd: SafeCommand | None = None
        self._last_cmd_v = np.zeros(kin.spec.n)
        self._telemetry: JointState | None = None
        self._track_err_since: float | None = None
        self._stall_anchor: tuple[np.ndarray, np.ndarray] | None = None   # (q_meas, q_cmd) per joint
        self._stop_latched_input = False
        self._grants: dict[int, PlanGrant] = {}
        self.fault_reasons: list[str] = []
        self.stop_t: float | None = None
        sp = kin.spec
        self._margin = np.radians(self.cfg.joint_margin_deg)
        self._vmax = sp.vmax * self.cfg.velocity_scale
        self._amax = sp.amax * self.cfg.acceleration_scale
        self._stopper = SetpointLimiter(sp.home, self._vmax, np.full(sp.n, np.radians(self.cfg.decel_deg_s2)))

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> SafetyState:
        return self.sm.state

    def _log(self, kind: str, detail: str) -> None:
        self.events.append((self.clock(), kind, detail))

    def fault(self, reason: str) -> None:
        if self.state is SafetyState.ESTOP:
            self._log("fault_during_estop", reason)
            return
        if self.state is SafetyState.FAULT:
            return                      # already latched; keep the original cause
        if self.sm.request(SafetyState.FAULT, "system", reason):
            self.fault_reasons.append(reason)
            self._grants.clear()
            self._begin_stop()
            self._log("fault", reason)

    def estop(self, actor: str = "stop_input", reason: str = "stop input") -> None:
        """Independent stop. Never derived from EEG. Latched until released + reset."""
        self._stop_latched_input = True
        self.sm.request(SafetyState.ESTOP, actor, reason)
        self._grants.clear()
        self._begin_stop()
        self._log("estop", reason)

    def release_stop_input(self) -> None:
        """Physical/soft stop input returned to normal. Does NOT leave ESTOP by itself."""
        self._stop_latched_input = False

    def reset(self, operator: str = "operator") -> bool:
        """Operator reset from FAULT/ESTOP to DISARMED once the causes are cleared."""
        if self.state is SafetyState.ESTOP and self._stop_latched_input:
            self._log("reset_refused", "stop input still engaged")
            return False
        if self.state is SafetyState.FAULT:
            problems = self._preconditions(check_state=False)
            if problems:
                self._log("reset_refused", "; ".join(problems))
                return False
        ok = self.sm.request(SafetyState.DISARMED, "operator", f"reset by {operator}")
        if ok:
            self.fault_reasons.clear()
        return ok

    def _preconditions(self, check_state: bool = True) -> list[str]:
        problems = []
        t = self.clock()
        for name in self.required_watchdogs:
            last = self.heartbeats.get(name)
            if last is None or t - last > self._timeout(name):
                problems.append(f"{name} not alive")
        tel = self._telemetry
        if tel is not None and not np.all(np.isfinite(tel.q)):
            problems.append("telemetry invalid")
        return problems

    def arm(self) -> bool:
        problems = self._preconditions()
        if problems:
            self._log("arm_refused", "; ".join(problems))
            return False
        return self.sm.request(SafetyState.READY, "operator", "armed")

    def activate(self, reason: str = "activated") -> bool:
        if self.state is not SafetyState.READY:
            return False
        problems = self._preconditions()
        if problems:
            self._log("activate_refused", "; ".join(problems))
            return False
        self._intent_hist.clear()
        if self._telemetry is not None:
            self._stopper.reset(self._telemetry.q)
        return self.sm.request(SafetyState.ACTIVE, "operator", reason)

    def pause(self, reason: str = "operator pause", actor: str = "operator") -> bool:
        ok = self.sm.request(SafetyState.READY, actor, reason)
        if ok:
            self._grants.clear()
            self._begin_stop()
        return ok

    def disarm(self) -> bool:
        ok = self.sm.request(SafetyState.DISARMED, "operator", "disarmed")
        self._grants.clear()
        return ok

    def begin_calibration(self) -> bool:
        return self.sm.request(SafetyState.CALIBRATING, "operator", "calibration")

    def end_calibration(self) -> bool:
        return self.sm.request(SafetyState.DISARMED, "operator", "calibration finished")

    # ------------------------------------------------------------ watchdogs
    def enable_bci_watchdogs(self, enabled: bool = True) -> None:
        if enabled:
            self.required_watchdogs |= {"signal", "decoder"}
        else:
            self.required_watchdogs -= {"signal", "decoder"}

    def heartbeat(self, name: str, t: float | None = None) -> None:
        self.heartbeats[name] = self.clock() if t is None else t

    def _timeout(self, name: str) -> float:
        return {"signal": self.cfg.signal_timeout_s, "decoder": self.cfg.decoder_timeout_s,
                "telemetry": self.cfg.telemetry_timeout_s}.get(name, 1.0)

    def tick(self) -> None:
        """Periodic supervision (call at control rate)."""
        t = self.clock()
        if self.state in (SafetyState.READY, SafetyState.ACTIVE):
            last = self.heartbeats.get("telemetry")
            if last is None or t - last > self.cfg.telemetry_timeout_s:
                self.fault("communication timeout: no robot telemetry")
                return
        if self.state is SafetyState.ACTIVE:
            for name in self.required_watchdogs - {"telemetry"}:
                last = self.heartbeats.get(name)
                if last is None or t - last > self._timeout(name):
                    # loss of the BCI chain is not a robot fault: stop, drop to READY, no auto-resume
                    self.pause(f"watchdog: {name} timeout", actor="system")
                    self._log("watchdog", name)
                    return
        for pid in [p for p, g in self._grants.items() if t - g.t_granted > g.ttl]:
            self._grants.pop(pid, None)

    # ------------------------------------------------------- manual priority
    def manual_input(self) -> None:
        self._last_manual = self.clock()
        self._intent_hist.clear()
        for pid in [p for p, g in self._grants.items() if g.source is not CommandSource.MANUAL]:
            self._grants.pop(pid, None)       # manual action cancels autonomous/BCI plans

    def manual_override_active(self) -> bool:
        return self._last_manual is not None and self.clock() - self._last_manual < self.cfg.manual_override_hold_s

    # ---------------------------------------------------------- intent gate
    def gate_intent(self, est: IntentEstimate) -> Intent | None:
        """Return the intent only once it is confident, clean and persistent."""
        self.heartbeat("decoder")
        if self.state is not SafetyState.ACTIVE or self.manual_override_active():
            self._intent_hist.clear()
            return None
        if (est.rejected or est.confidence < self.cfg.confidence_threshold
                or est.quality < self.cfg.quality_min):
            self._intent_hist.clear()          # any doubt breaks the chain
            return None
        if est.intent is Intent.REST:
            self._intent_hist.clear()
            return Intent.REST
        h = self._intent_hist
        if h and h[-1].intent is not est.intent:
            h.clear()
        h.append(est)
        cut = est.timestamp - self.cfg.persistence_window_s
        while h and h[0].timestamp < cut:
            h.pop(0)
        if len(h) >= self.cfg.persistence_required:
            return est.intent
        return None

    # ------------------------------------------------------------ telemetry
    def observe_telemetry(self, js: JointState) -> None:
        t = self.clock()
        q = np.asarray(js.q, float)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(js.qd))):
            self._telemetry = js
            self.fault("anomaly: non-finite joint telemetry")
            return
        self.heartbeat("telemetry")
        self._telemetry = js
        if self.state in (SafetyState.FAULT, SafetyState.ESTOP, SafetyState.DISARMED, SafetyState.CALIBRATING):
            return
        hard = np.radians(2.0)
        if np.any(q < self.kin.spec.lower - hard) or np.any(q > self.kin.spec.upper + hard):
            self.fault("anomaly: measured joint position beyond hard limit")
            return
        if np.any(np.abs(js.qd) > np.radians(self.cfg.velocity_spike_deg_s)):
            self.fault("anomaly: joint velocity spike")
            return
        if self._last_cmd is None:
            self._stall_anchor = None
        else:
            self._check_stall(q, np.asarray(self._last_cmd.q, float))
            if self.state is SafetyState.FAULT:
                return
            err = np.max(np.abs(np.asarray(self._last_cmd.q) - q))
            if err > np.radians(self.cfg.tracking_error_max_deg):
                self._track_err_since = self._track_err_since or t
                if t - self._track_err_since > self.cfg.tracking_error_persist_s:
                    self.fault(f"anomaly: tracking error {np.degrees(err):.1f} deg")
            else:
                self._track_err_since = None

    def _check_stall(self, q: np.ndarray, q_cmd: np.ndarray) -> None:
        """Per-joint stall detection: the command has travelled `stall_command_deg` since the
        joint last moved by `stall_motion_deg`. Catches a stuck joint / dead actuator / commands
        that never reach the device long before the absolute tracking-error limit is hit."""
        if self._stall_anchor is None or len(self._stall_anchor[0]) != len(q):
            self._stall_anchor = (q.copy(), q_cmd.copy())
            return
        qa, ca = self._stall_anchor
        moved = np.abs(q - qa) > np.radians(self.cfg.stall_motion_deg)
        qa[moved], ca[moved] = q[moved], q_cmd[moved]
        travel = np.abs(q_cmd - ca)
        # the command moving *towards* the measured position (e.g. a stop/hold snapping back)
        # is not a stall: require the commanded travel to also increase the error
        away = np.abs(q_cmd - q) > np.abs(ca - qa)
        bad = (travel > np.radians(self.cfg.stall_command_deg)) & away & ~moved
        if np.any(bad):
            j = int(np.argmax(np.where(bad, travel, 0)))
            self.fault(f"anomaly: joint {j} stalled (command moved {np.degrees(travel[j]):.1f} deg, "
                       f"joint < {self.cfg.stall_motion_deg} deg)")

    # --------------------------------------------------------- plans & cmds
    def authorize_plan(self, q_path: np.ndarray, source: CommandSource, intent: Intent | None,
                       duration: float, dt_path: float | None = None) -> tuple[int | None, list[str]]:
        """Validate a whole joint path before execution. Returns (plan_id or None, reasons)."""
        reasons = []
        if self.state is not SafetyState.ACTIVE:
            reasons.append(f"state {self.state.value}")
        if source is not CommandSource.MANUAL and self.manual_override_active():
            reasons.append("manual override active")
        Q = np.atleast_2d(q_path)
        for q in Q:
            if not self.kin.within_limits(q, self._margin):
                reasons.append("path leaves joint limits")
                break
            if self.kin.self_collision(q):
                reasons.append("path in self-collision")
                break
            if self.kin.fk(q)[2] < self.kin.spec.min_z:
                reasons.append("path below table plane")
                break
        if reasons:
            self._log("plan_refused", "; ".join(reasons))
            return None, reasons
        pid = next(self._plan_ids)
        self._grants[pid] = PlanGrant(pid, self.clock(), max(self.cfg.plan_ttl_s, duration + 1.0), source, intent, Q)
        return pid, []

    def cancel_plans(self) -> None:
        self._grants.clear()

    def authorize(self, req: MotionRequest) -> Decision:
        reasons = []
        t = self.clock()
        if self.state is not SafetyState.ACTIVE:
            reasons.append(f"state {self.state.value}")
        if req.source is not CommandSource.MANUAL:
            if self.manual_override_active():
                reasons.append("manual override active")
            g = self._grants.get(req.plan_id) if req.plan_id is not None else None
            if g is None:
                reasons.append("no valid plan grant")
        q, qd = np.asarray(req.q, float), np.asarray(req.qd, float)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd)) and np.isfinite(req.gripper)):
            reasons.append("non-finite command")
        else:
            if not self.kin.within_limits(q, self._margin):
                reasons.append("joint limit")
            if np.any(np.abs(qd) > self._vmax * self.cfg.velocity_tolerance):
                reasons.append("velocity limit")
            if self._last_cmd is not None:
                dt = max(t - self._last_cmd.t, self.dt)
                step_v = np.abs(q - np.asarray(self._last_cmd.q)) / dt
                if np.any(step_v > self._vmax * self.cfg.velocity_tolerance + 1e-9):
                    reasons.append("step exceeds velocity limit")
                acc = np.abs(qd - self._last_cmd_v) / dt
                if np.any(acc > self._amax * self.cfg.velocity_tolerance * 1.5 + 1e-9):
                    reasons.append("acceleration limit")
            if self.kin.self_collision(q):
                reasons.append("self-collision")
            if self.kin.fk(q)[2] < self.kin.spec.min_z:
                reasons.append("below table plane")
            if not 0.0 <= req.gripper <= 1.0:
                reasons.append("gripper out of range")
        if reasons:
            return Decision(False, None, reasons)
        cmd = self._sign(q, qd, req.gripper, req.source.value, "motion")
        self._last_cmd_v = qd
        self._stopper.reset(q, qd)
        return Decision(True, cmd, [])

    def _sign(self, q, qd, gripper, source, kind) -> SafeCommand:
        t = self.clock()
        c = SafeCommand(next(self._seq), t, tuple(map(float, q)), tuple(map(float, qd)), float(gripper),
                        source, kind, t + self.cfg.command_timeout_s)
        mac = hmac.new(self.__key, c.payload(), hashlib.sha256).digest()
        c = SafeCommand(**{**c.__dict__, "mac": mac})
        self._last_cmd = c
        return c

    # ------------------------------------------------------------- stopping
    def _begin_stop(self) -> None:
        self.stop_t = self.clock()
        if self._last_cmd is not None:
            self._stopper.reset(self._last_cmd.q, self._last_cmd_v)
        elif self._telemetry is not None:
            self._stopper.reset(self._telemetry.q)

    def hold_command(self) -> SafeCommand | None:
        """Command issued whenever motion is not authorised: controlled deceleration to
        standstill, then hold the reached position. Always allowed (stopping is safe)."""
        if self._last_cmd is None and self._telemetry is None:
            return None
        q, v = self._stopper.stop(self.dt)
        q = self.kin.clamp(q)
        kind = "stop" if np.any(np.abs(v) > 1e-6) else "hold"
        grip = self._last_cmd.gripper if self._last_cmd is not None else 1.0
        self._last_cmd_v = v
        return self._sign(q, v, grip, "safety", kind)
