"""Trajectory generation under velocity / acceleration limits.

* `JointTrajectory`: synchronised straight-line joint-space motion with a
  trapezoidal (or triangular) time-scaling; every joint respects its own vmax/amax.
* `cartesian_line`: straight end-effector line, solved by IK per waypoint, then
  time-scaled so the fastest joint stays within its limits.
* `SetpointLimiter`: online second-order limiter that turns any stream of joint
  targets into a velocity/acceleration-bounded command (also used for controlled stops).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from exoarm.kinematics.arm import ArmKinematics


@dataclass
class TrapezoidProfile:
    """s(t) from 0 to 1 with |s'| <= vs, |s''| <= as_."""

    vs: float
    as_: float

    def __post_init__(self):
        self.ta = self.vs / self.as_
        if self.as_ * self.ta ** 2 >= 1.0:          # triangular: never reaches vs
            self.ta = np.sqrt(1.0 / self.as_)
            self.vpeak = self.as_ * self.ta
            self.tc = 0.0
        else:
            self.vpeak = self.vs
            self.tc = (1.0 - self.as_ * self.ta ** 2) / self.vs
        self.T = 2 * self.ta + self.tc

    def __call__(self, t: float) -> tuple[float, float, float]:
        t = float(np.clip(t, 0.0, self.T))
        a, ta, tc, vp = self.as_, self.ta, self.tc, self.vpeak
        if t < ta:
            return 0.5 * a * t * t, a * t, a
        if t < ta + tc:
            return 0.5 * a * ta * ta + vp * (t - ta), vp, 0.0
        td = self.T - t
        return 1.0 - 0.5 * a * td * td, a * td, -a


class JointTrajectory:
    def __init__(self, q0, q1, vmax, amax):
        self.q0, self.q1 = np.asarray(q0, float), np.asarray(q1, float)
        dq = self.q1 - self.q0
        self.dq = dq
        mag = np.abs(dq)
        if mag.max() < 1e-12:
            self.profile = None
            self.duration = 0.0
            return
        with np.errstate(divide="ignore"):
            vs = np.min(np.where(mag > 1e-12, np.asarray(vmax) / mag, np.inf))
            as_ = np.min(np.where(mag > 1e-12, np.asarray(amax) / mag, np.inf))
        self.profile = TrapezoidProfile(vs, as_)
        self.duration = self.profile.T

    def sample(self, t: float):
        if self.profile is None:
            return self.q1.copy(), np.zeros_like(self.q1), np.zeros_like(self.q1)
        s, sd, sdd = self.profile(t)
        return self.q0 + s * self.dq, sd * self.dq, sdd * self.dq


class PathTrajectory:
    """Joint-space waypoints (from a Cartesian path) with a common time scaling."""

    def __init__(self, Q: np.ndarray, vmax, amax):
        self.Q = np.asarray(Q, float)
        n = len(self.Q)
        self.s_grid = np.linspace(0, 1, n)
        dQds = np.gradient(self.Q, self.s_grid, axis=0)
        d2Qds2 = np.gradient(dQds, self.s_grid, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            vs = np.nanmin(np.where(np.abs(dQds) > 1e-9, vmax / np.abs(dQds), np.inf))
            # conservative: s'' bound from first derivative, plus centripetal-like term s'^2 * Q''
            as_ = np.nanmin(np.where(np.abs(dQds) > 1e-9, 0.5 * np.asarray(amax) / np.abs(dQds), np.inf))
            curv = np.nanmax(np.abs(d2Qds2) / (0.5 * np.asarray(amax)))
        if np.isfinite(curv) and curv > 0:
            vs = min(vs, np.sqrt(1.0 / curv))
        self.profile = TrapezoidProfile(float(vs), float(as_))
        self.duration = self.profile.T

    def sample(self, t: float):
        s, sd, sdd = self.profile(t)
        q = np.array([np.interp(s, self.s_grid, self.Q[:, j]) for j in range(self.Q.shape[1])])
        dQds = np.array([np.interp(s, self.s_grid, np.gradient(self.Q[:, j], self.s_grid))
                         for j in range(self.Q.shape[1])])
        return q, sd * dQds, sdd * dQds


def cartesian_line(kin: ArmKinematics, q_start, p_goal, n: int = 40) -> np.ndarray | None:
    """IK along a straight line from FK(q_start) to p_goal. None if any waypoint fails
    (unreachable, outside limits, self-collision, or a branch jump)."""
    p0 = kin.fk(q_start)
    Q = [np.asarray(q_start, float)]
    for s in np.linspace(0, 1, n)[1:]:
        q = kin.ik(p0 + s * (np.asarray(p_goal) - p0), q_seed=Q[-1])
        if q is None or np.max(np.abs(q - Q[-1])) > 0.35:     # > 20° jump between waypoints
            return None
        Q.append(q)
    return np.array(Q)


class SetpointLimiter:
    """Online tracking of a target with |v| <= vmax and |a| <= amax per joint.

    Known discretisation effect: on the single step where a joint arrives at its target
    the velocity is set to zero, which can be a change of up to 2·amax·dt (tested)."""

    def __init__(self, q0, vmax, amax):
        self.q = np.asarray(q0, float).copy()
        self.v = np.zeros_like(self.q)
        self.vmax, self.amax = np.asarray(vmax, float), np.asarray(amax, float)

    def reset(self, q, v=None):
        self.q = np.asarray(q, float).copy()
        self.v = np.zeros_like(self.q) if v is None else np.asarray(v, float).copy()

    def step(self, target, dt: float, vmax_scale: float = 1.0):
        vmax = self.vmax * vmax_scale
        err = np.asarray(target, float) - self.q
        # largest velocity that can still stop at the target in discrete time with amax:
        # solve v^2/(2a) + v*dt/2 = |e|  ->  v = -a dt/2 + sqrt((a dt/2)^2 + 2 a |e|)
        adt = 0.5 * self.amax * dt
        v_stop = -adt + np.sqrt(adt ** 2 + 2 * self.amax * np.abs(err))
        v_des = np.sign(err) * np.minimum(vmax, v_stop)
        dv = np.clip(v_des - self.v, -self.amax * dt, self.amax * dt)
        self.v = self.v + dv
        step = self.v * dt
        # do not overshoot
        over = np.abs(step) > np.abs(err)
        step[over] = err[over]
        self.v[over] = 0.0 if dt > 0 else self.v[over]
        self.q = self.q + step
        return self.q.copy(), self.v.copy()

    def stop(self, dt: float, decel=None):
        """Controlled stop: decelerate to zero velocity, hold the reached position."""
        a = self.amax if decel is None else np.asarray(decel, float)
        dv = np.clip(-self.v, -a * dt, a * dt)
        self.v = self.v + dv
        self.q = self.q + self.v * dt
        return self.q.copy(), self.v.copy()
