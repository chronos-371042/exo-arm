"""Plan execution at control rate. Every setpoint goes through the supervisor."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from exoarm.autonomy.planner import MotionPlan
from exoarm.core.types import CommandSource
from exoarm.safety.supervisor import MotionRequest, SafetySupervisor


@dataclass
class ExecStatus:
    plan_id: int | None
    label: str
    progress: float
    done: bool


class MotionExecutor:
    def __init__(self, supervisor: SafetySupervisor, transport, feedback=None):
        self.sup = supervisor
        self.transport = transport
        self.feedback = feedback
        self.plan: MotionPlan | None = None
        self.plan_id: int | None = None
        self.source = CommandSource.AUTONOMY
        self.t_start = 0.0
        self.completed: list[tuple[float, str, float]] = []      # (t, label, duration)
        self.refusals: list[tuple[float, list[str]]] = []
        self.last_cmd = None

    @property
    def busy(self) -> bool:
        return self.plan is not None

    def submit(self, plan: MotionPlan, source: CommandSource, intent=None) -> tuple[bool, list[str]]:
        pid, reasons = self.sup.authorize_plan(plan.q_path, source, intent, plan.duration)
        if pid is None:
            self.refusals.append((self.sup.clock(), reasons))
            return False, reasons
        self.plan, self.plan_id, self.source = plan, pid, source
        self.t_start = self.sup.clock()
        return True, []

    def cancel(self, reason: str = "") -> None:
        if self.plan is not None and self.feedback:
            self.feedback.publish("motion_cancelled", {"reason": reason, "label": self.plan.candidate.note})
        self.plan, self.plan_id = None, None

    def _sample(self, t: float):
        plan = self.plan
        tt = t - self.t_start
        for s in plan.segments:
            if tt <= s.duration:
                q, qd, _ = s.traj.sample(min(tt, s.traj.duration))
                frac = min(1.0, tt / max(s.duration - 0.3, 1e-6)) if s.g0 != s.g1 else 1.0
                return q, qd, s.g0 + (s.g1 - s.g0) * frac, s.label, False
            tt -= s.duration
        last = plan.segments[-1]
        q, _, _ = last.traj.sample(last.traj.duration)
        return q, np.zeros_like(q), last.g1, last.label, True

    def tick(self) -> ExecStatus:
        t = self.sup.clock()
        if self.plan is not None:
            q, qd, g, label, done = self._sample(t)
            dec = self.sup.authorize(MotionRequest(q, qd, g, self.source, self.plan_id, label))
            if dec.allowed:
                self.transport.send(dec.command)
                self.last_cmd = dec.command
                pid = self.plan_id
                if done:
                    dur = t - self.t_start
                    self.completed.append((t, self.plan.candidate.note or self.plan.candidate.command.value, dur))
                    if self.feedback:
                        self.feedback.publish("motion_complete", {"command": self.plan.candidate.command.value,
                                                                  "duration_s": dur, "goal": self.plan.candidate.goal})
                    self.plan, self.plan_id = None, None
                return ExecStatus(pid, label, min(1.0, (t - self.t_start) / max(1e-6, self.plan.duration))
                                  if self.plan else 1.0, done)
            self.refusals.append((t, dec.reasons))
            self.cancel("; ".join(dec.reasons))
        cmd = self.sup.hold_command()
        if cmd is not None:
            self.transport.send(cmd)
            self.last_cmd = cmd
        return ExecStatus(None, "hold", 0.0, True)
