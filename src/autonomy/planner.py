"""Action-candidate generation and motion planning (shared autonomy).

Stages (kept separate on purpose):
  1. candidates()  RobotCommand + world state -> ActionCandidate(s) (Cartesian
                   waypoints + gripper states), with optional assistance blending
                   toward the inferred goal object.
  2. plan()        ActionCandidate -> MotionPlan (joint paths via IK, time-scaled
                   under the arm's velocity/acceleration limits). Infeasible
                   candidates are dropped; the next candidate is tried.
  3. safety        MotionPlan is submitted to SafetySupervisor.authorize_plan by the
                   executor — the planner itself cannot command anything.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from exoarm.autonomy.goals import GoalInference
from exoarm.core.types import RobotCommand
from exoarm.kinematics.arm import ArmKinematics
from exoarm.kinematics.trajectory import JointTrajectory, PathTrajectory, cartesian_line

DIRECTIONS = {
    RobotCommand.MOVE_LEFT: np.array([0.0, 1.0, 0.0]),
    RobotCommand.MOVE_RIGHT: np.array([0.0, -1.0, 0.0]),
    RobotCommand.MOVE_UP: np.array([0.0, 0.0, 1.0]),
    RobotCommand.MOVE_DOWN: np.array([0.0, 0.0, -1.0]),
}


@dataclass
class Waypoint:
    p: np.ndarray | None          # Cartesian target (None = stay)
    gripper: float                # 0 closed .. 1 open
    label: str = ""


@dataclass
class ActionCandidate:
    command: RobotCommand
    waypoints: list[Waypoint]
    assisted: bool = False
    goal: str | None = None
    alpha: float = 0.0
    note: str = ""


@dataclass
class Segment:
    traj: object                   # JointTrajectory | PathTrajectory
    g0: float
    g1: float
    label: str
    duration: float


@dataclass
class MotionPlan:
    candidate: ActionCandidate
    segments: list[Segment]
    q_path: np.ndarray             # all joint waypoints (for safety validation)
    duration: float
    meta: dict = field(default_factory=dict)


class SharedAutonomyPlanner:
    def __init__(self, kin: ArmKinematics, step_m: float = 0.03, assist_alpha_max: float = 0.7,
                 goal_confidence_min: float = 0.6, grip_speed: float = 2.0):
        self.kin = kin
        self.step = step_m
        self.alpha_max = assist_alpha_max
        self.goal_min = goal_confidence_min
        self.grip_speed = grip_speed            # opening fraction per second
        self.goals = GoalInference()

    # ------------------------------------------------------------ candidates
    def direction(self, cmd: RobotCommand, ee: np.ndarray) -> np.ndarray | None:
        if cmd in DIRECTIONS:
            return DIRECTIONS[cmd]
        if cmd in (RobotCommand.EXTEND, RobotCommand.RETRACT):
            r = np.array([ee[0], ee[1], 0.0])
            n = np.linalg.norm(r)
            r = r / n if n > 1e-6 else np.array([1.0, 0, 0])
            return r if cmd is RobotCommand.EXTEND else -r
        return None

    def candidates(self, cmd: RobotCommand, q: np.ndarray, gripper: float,
                   objects: dict[str, np.ndarray] | None = None, holding: str | None = None) -> list[ActionCandidate]:
        if cmd is RobotCommand.STOP:
            raise ValueError("STOP is handled by the safety layer, never planned")
        ee = self.kin.fk(q)
        if objects is not None:
            self.goals.set_goals({k: v for k, v in objects.items() if k != holding})
        d = self.direction(cmd, ee)
        if d is not None:
            self.goals.observe(ee, d)
            user = ee + self.step * d
            out = []
            name, conf = self.goals.best()
            if name is not None and conf >= self.goal_min and holding is None:
                alpha = self.alpha_max * (conf - self.goal_min) / max(1e-9, 1 - self.goal_min)
                g = self.goals.goals[name] + np.array([0, 0, 0.0])
                to_goal = g - ee
                dist = np.linalg.norm(to_goal)
                if dist > 1e-3:
                    assist = ee + min(self.step, dist) * to_goal / dist
                    blended = (1 - alpha) * user + alpha * assist
                    out.append(ActionCandidate(cmd, [Waypoint(blended, gripper, "assisted step")], True, name,
                                               float(alpha), f"blend toward {name} (p={conf:.2f})"))
            out.append(ActionCandidate(cmd, [Waypoint(user, gripper, "user step")]))
            # fallback: smaller step if the full step is infeasible (e.g. at workspace border)
            out.append(ActionCandidate(cmd, [Waypoint(ee + 0.4 * self.step * d, gripper, "short step")],
                                       note="reduced step"))
            return out
        if cmd is RobotCommand.GRASP:
            if holding:
                return []
            target = self._grasp_target(ee, objects)
            if target is None:
                return [ActionCandidate(cmd, [Waypoint(None, 0.0, "close")], note="no object in reach: close only")]
            name, p = target
            pre = p + np.array([0, 0, 0.06])
            lift = p + np.array([0, 0, 0.07])
            return [ActionCandidate(cmd, [Waypoint(None, 1.0, "open"), Waypoint(pre, 1.0, "pre-grasp"),
                                          Waypoint(p, 1.0, "approach"), Waypoint(None, 0.0, "close"),
                                          Waypoint(lift, 0.0, "lift")], True, name, 1.0, f"grasp {name}")]
        if cmd is RobotCommand.RELEASE:
            wps = []
            if holding and ee[2] > 0.05:
                wps.append(Waypoint(np.array([ee[0], ee[1], max(0.035, ee[2] - 0.04)]), gripper, "lower"))
            wps.append(Waypoint(None, 1.0, "open"))
            return [ActionCandidate(cmd, wps, note="release")]
        return []                    # IDLE / HOLD: no motion

    def fingertip_clearance(self, q) -> float:
        """Lowest point of the finger boxes above the table for joint pose q (3-DOF pitch chain)."""
        g = self.kin.spec.gripper
        fl, hz = float(g.get("finger_length", 0.05)), 0.012
        pitch = float(q[1] + q[2]) * (-np.sign(self.kin.spec.joints[1].axis[1]))
        z = self.kin.fk(q)[2]
        return z - 0.5 * fl * abs(np.sin(pitch)) - hz * abs(np.cos(pitch))

    def grasp_point(self, p_obj, ee=None, top_z: float | None = None) -> np.ndarray | None:
        """Lowest grasp height at the object's x,y whose fingers clear the table by 5 mm
        and still overlap the object (grasp centre at least 8 mm below its top)."""
        p = np.asarray(p_obj, float).copy()
        top = top_z if top_z is not None else 2 * p[2]
        for z in np.arange(p[2], top - 0.008 + 1e-9, 0.002):
            cand = np.array([p[0], p[1], z])
            q = self.kin.ik(cand, None if ee is None else self.kin.ik(ee))
            if q is not None and self.fingertip_clearance(q) >= 0.005 \
                    and self.kin.is_reachable(cand + [0, 0, 0.06], q):
                return cand
        return None

    def _grasp_target(self, ee, objects):
        if not objects:
            return None
        name, conf = self.goals.best()
        choices = []
        for k, p in objects.items():
            p = self.grasp_point(p)
            if p is None:
                continue
            dist = np.linalg.norm(p - ee)
            bonus = 0.15 if (k == name and conf >= self.goal_min) else 0.0
            choices.append((dist - bonus, k, p))
        if not choices:
            return None
        _, k, p = min(choices, key=lambda c: c[0])
        if np.linalg.norm(p - ee) > 0.25 and not (k == name and conf >= self.goal_min):
            return None        # nothing near and no inferred goal: do not wander off autonomously
        return k, p

    # --------------------------------------------------------------- plan
    def plan(self, cand: ActionCandidate, q0: np.ndarray, gripper0: float,
             vmax_scale: float = 0.6) -> MotionPlan | None:
        spec = self.kin.spec
        vmax, amax = spec.vmax * vmax_scale, spec.amax * vmax_scale
        q, g = np.asarray(q0, float), float(gripper0)
        segs, path = [], [q.copy()]
        for wp in cand.waypoints:
            if wp.p is not None:
                if not self.kin.is_reachable(wp.p, q):
                    return None
                Q = cartesian_line(self.kin, q, wp.p, n=max(8, int(np.linalg.norm(wp.p - self.kin.fk(q)) / 0.005)))
                if Q is None:
                    qg = self.kin.ik(wp.p, q)
                    if qg is None:
                        return None
                    tr = JointTrajectory(q, qg, vmax, amax)       # joint-space fallback
                    Q = np.linspace(q, qg, 20)
                else:
                    tr = PathTrajectory(Q, vmax, amax)
                segs.append(Segment(tr, g, wp.gripper, wp.label, tr.duration))
                path.extend(Q[1:])
                q = Q[-1]
            if wp.gripper != g and wp.p is None:
                T = abs(wp.gripper - g) / self.grip_speed + 0.3     # settle time for contact
                segs.append(Segment(JointTrajectory(q, q, vmax, amax), g, wp.gripper, wp.label, T))
            g = wp.gripper
        if not segs:
            return None
        return MotionPlan(cand, segs, np.array(path), float(sum(s.duration for s in segs)))

    def best_plan(self, cands: list[ActionCandidate], q0, gripper0) -> MotionPlan | None:
        for c in cands:
            p = self.plan(c, q0, gripper0)
            if p is not None:
                return p
        return None
