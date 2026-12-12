"""Serial-arm kinematics: FK, Jacobian, IK, limits, singularity, self-collision, workspace.

The chain is defined generically (URDF-style joint origins + axes) so the same code
serves any revolute serial arm loaded from configs/arm.yaml or a URDF file. For the
reference yaw-pitch-pitch geometry an analytic IK is used; otherwise damped
least-squares numeric IK.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def rot_axis(axis: np.ndarray, q: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)


def rpy_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    Rx = rot_axis([1, 0, 0], r)
    Ry = rot_axis([0, 1, 0], p)
    Rz = rot_axis([0, 0, 1], y)
    return Rz @ Ry @ Rx


def transform(R=np.eye(3), p=(0, 0, 0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


@dataclass
class JointSpec:
    name: str
    axis: np.ndarray
    origin_xyz: np.ndarray      # in parent link frame
    origin_rpy: np.ndarray
    lower: float                # rad
    upper: float
    vmax: float                 # rad/s
    amax: float                 # rad/s²
    torque_max: float = 5.0


@dataclass
class ArmSpec:
    name: str
    joints: list[JointSpec]
    tool_xyz: np.ndarray        # grasp centre in last joint's frame
    mount: np.ndarray
    base_height: float
    link_lengths: dict[str, float]
    link_radii: dict[str, float]
    link_masses: dict[str, float]
    gripper: dict
    home: np.ndarray
    min_z: float = 0.0
    min_radius: float = 0.0
    collision_margin: float = 0.01
    manipulability_min: float = 0.002
    extra: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.joints)

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.lower for j in self.joints])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.upper for j in self.joints])

    @property
    def vmax(self) -> np.ndarray:
        return np.array([j.vmax for j in self.joints])

    @property
    def amax(self) -> np.ndarray:
        return np.array([j.amax for j in self.joints])

    @classmethod
    def from_config(cls, cfg: dict) -> "ArmSpec":
        a = cfg["arm"] if "arm" in cfg else cfg
        L = a["links"]
        h = float(a["base_height"])
        l1, l2, lg = (float(L["upper_arm"]["length"]), float(L["forearm"]["length"]),
                      float(L["gripper"]["length"]))
        origins = [np.zeros(3), np.array([0, 0, h]), np.array([l1, 0, 0])]
        joints = []
        for i, j in enumerate(a["joints"]):
            o = np.array(j.get("origin_xyz", origins[i] if i < len(origins) else [l1, 0, 0]), float)
            joints.append(JointSpec(
                name=j["name"], axis=np.array(j["axis"], float), origin_xyz=o,
                origin_rpy=np.array(j.get("origin_rpy", [0, 0, 0]), float),
                lower=np.radians(j["lower_deg"]), upper=np.radians(j["upper_deg"]),
                vmax=np.radians(j["vmax_deg"]), amax=np.radians(j["amax_deg"]),
                torque_max=float(j.get("torque_max", 5.0))))
        ws = a.get("workspace", {})
        return cls(
            name=a.get("name", "arm"), joints=joints, tool_xyz=np.array([l2 + lg, 0, 0]),
            mount=np.array(a.get("mount_position", [0, 0, 0]), float), base_height=h,
            link_lengths={"upper_arm": l1, "forearm": l2, "gripper": lg},
            link_radii={k: float(v["radius"]) for k, v in L.items()},
            link_masses={k: float(v.get("mass", 0.2)) for k, v in L.items() if k != "base"},
            gripper=dict(a.get("gripper", {})), home=np.radians(a.get("home_deg", [0] * len(joints))),
            min_z=float(ws.get("min_z", 0.0)), min_radius=float(ws.get("min_radius", 0.0)),
            collision_margin=float(a.get("self_collision", {}).get("margin", 0.01)),
            manipulability_min=float(a.get("singularity", {}).get("manipulability_min", 0.002)))


class ArmKinematics:
    def __init__(self, spec: ArmSpec):
        self.spec = spec
        self._analytic = self._is_yaw_pitch_pitch()

    # --- forward kinematics ----------------------------------------------
    def frames(self, q) -> list[np.ndarray]:
        """World transforms of each joint frame (after its rotation) and the tool."""
        q = np.asarray(q, float)
        T = transform(p=self.spec.mount)
        out = []
        for j, qi in zip(self.spec.joints, q):
            T = T @ transform(rpy_matrix(j.origin_rpy), j.origin_xyz) @ transform(rot_axis(j.axis, qi))
            out.append(T.copy())
        out.append(T @ transform(p=self.spec.tool_xyz))
        return out

    def fk(self, q) -> np.ndarray:
        return self.frames(q)[-1][:3, 3].copy()

    def joint_positions(self, q) -> np.ndarray:
        """Points: base, joint origins..., tool. Used for collision capsules."""
        fr = self.frames(q)
        pts = [self.spec.mount.copy()] + [f[:3, 3] for f in fr]
        return np.array(pts)

    def jacobian(self, q) -> np.ndarray:
        """3×n positional geometric Jacobian."""
        fr = self.frames(q)
        pe = fr[-1][:3, 3]
        J = np.zeros((3, self.spec.n))
        for i, (j, f) in enumerate(zip(self.spec.joints, fr[:-1])):
            z = f[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
            J[:, i] = np.cross(z, pe - f[:3, 3])
        return J

    def manipulability(self, q) -> float:
        J = self.jacobian(q)
        return float(np.sqrt(max(0.0, np.linalg.det(J @ J.T))))

    def near_singular(self, q) -> bool:
        return self.manipulability(q) < self.spec.manipulability_min

    # --- limits -------------------------------------------------------------
    def within_limits(self, q, margin: float = 0.0) -> bool:
        q = np.asarray(q)
        return bool(np.all(q >= self.spec.lower + margin) and np.all(q <= self.spec.upper - margin))

    def clamp(self, q, margin: float = 0.0) -> np.ndarray:
        return np.clip(q, self.spec.lower + margin, self.spec.upper - margin)

    # --- inverse kinematics -------------------------------------------------
    def _is_yaw_pitch_pitch(self) -> bool:
        s = self.spec
        if s.n != 3:
            return False
        ax = [j.axis / np.linalg.norm(j.axis) for j in s.joints]
        return (np.allclose(np.abs(ax[0]), [0, 0, 1]) and np.allclose(np.abs(ax[1]), [0, 1, 0])
                and np.allclose(ax[1], ax[2]) and np.allclose(s.joints[2].origin_xyz[1:], 0)
                and np.allclose(s.joints[0].origin_xyz[:2], 0) and np.allclose(s.joints[1].origin_xyz[:2], 0)
                and np.allclose(s.tool_xyz[1:], 0) and all(np.allclose(j.origin_rpy, 0) for j in s.joints))

    def ik_all(self, p) -> list[np.ndarray]:
        """All analytic solutions (no limit filtering)."""
        s = self.spec
        p = np.asarray(p, float) - s.mount
        h = s.joints[0].origin_xyz[2] + s.joints[1].origin_xyz[2]
        l1 = s.joints[2].origin_xyz[0]
        l2 = s.tool_xyz[0]
        sy = np.sign(s.joints[0].axis[2])
        sp = -np.sign(s.joints[1].axis[1])          # +1 when axis is -y (positive = lift)
        sols = []
        r_xy = np.hypot(p[0], p[1])
        zz = p[2] - h
        for flip in (False, True):
            q1 = np.arctan2(p[1], p[0]) + (np.pi if flip else 0.0)
            r = -r_xy if flip else r_xy
            D = (r * r + zz * zz - l1 * l1 - l2 * l2) / (2 * l1 * l2)
            if abs(D) > 1 + 1e-12:
                continue
            D = np.clip(D, -1, 1)
            for s3 in (-1, 1):
                q3 = s3 * np.arccos(D)
                q2 = np.arctan2(zz, r) - np.arctan2(l2 * np.sin(q3), l1 + l2 * np.cos(q3))
                q = np.array([sy * q1, sp * q2, sp * q3])
                q = (q + np.pi) % (2 * np.pi) - np.pi
                sols.append(q)
        return sols

    def ik(self, p, q_seed=None, check_collision: bool = True) -> np.ndarray | None:
        """Closest-to-seed solution inside joint limits (and collision-free), else None."""
        q_seed = self.spec.home if q_seed is None else np.asarray(q_seed, float)
        if self._analytic:
            cands = self.ik_all(p)
        else:
            q = self.ik_numeric(p, q_seed)
            cands = [] if q is None else [q]
        ok = [q for q in cands if self.within_limits(q)
              and np.linalg.norm(self.fk(q) - p) < 1e-6
              and (not check_collision or not self.self_collision(q))]
        if not ok:
            return None
        return min(ok, key=lambda q: np.linalg.norm(q - q_seed))

    def ik_numeric(self, p, q0, iters: int = 200, tol: float = 1e-6, damping: float = 0.02):
        q = np.array(q0, float)
        for _ in range(iters):
            e = np.asarray(p) - self.fk(q)
            if np.linalg.norm(e) < tol:
                return q
            J = self.jacobian(q)
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(3), e)
            q = self.clamp(q + dq)
        return q if np.linalg.norm(np.asarray(p) - self.fk(q)) < 1e-4 else None

    # --- self-collision -----------------------------------------------------
    def capsules(self, q) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
        pts = self.joint_positions(q)
        s = self.spec
        R = s.link_radii
        shoulder, elbow, tool = pts[2], pts[3], pts[4]
        fr = self.frames(q)
        wrist = fr[2][:3, 3] + fr[2][:3, :3] @ np.array([s.link_lengths["forearm"], 0, 0])
        tip = tool + fr[2][:3, :3] @ np.array([s.gripper.get("finger_length", 0.05) * 0.5, 0, 0])
        return {
            "base": (s.mount.copy(), s.mount + np.array([0, 0, s.base_height]), R.get("base", 0.04)),
            "upper_arm": (shoulder, elbow, R.get("upper_arm", 0.03)),
            "forearm": (elbow, wrist, R.get("forearm", 0.025)),
            "gripper": (wrist, tip, R.get("gripper", 0.02)),
        }

    TABLE_ALLOWANCE = 0.012
    PAIRS = (("base", "forearm"), ("base", "gripper"), ("upper_arm", "gripper"))

    def collision_distances(self, q) -> dict[str, float]:
        c = self.capsules(q)
        out = {}
        for a, b in self.PAIRS:
            d = segment_distance(c[a][0], c[a][1], c[b][0], c[b][1])
            out[f"{a}-{b}"] = d - c[a][2] - c[b][2]
        # environment: lowest point of distal capsules vs. table plane (z = 0). The gripper
        # capsule radius over-approximates the finger half-height by ~1 cm, hence the allowance.
        zmin = min(min(c[k][0][2], c[k][1][2]) - c[k][2] for k in ("forearm", "gripper"))
        out["table"] = zmin + self.TABLE_ALLOWANCE
        return out

    def self_collision(self, q) -> bool:
        return any(d < self.spec.collision_margin for d in self.collision_distances(q).values())

    # --- workspace ------------------------------------------------------------
    def sample_workspace(self, n: int = 20000, seed: int = 0, collision_free: bool = True) -> np.ndarray:
        rng = np.random.default_rng(seed)
        Q = rng.uniform(self.spec.lower, self.spec.upper, size=(n, self.spec.n))
        pts = []
        for q in Q:
            if collision_free and self.self_collision(q):
                continue
            p = self.fk(q)
            if p[2] >= self.spec.min_z:
                pts.append(p)
        return np.array(pts)

    def is_reachable(self, p, q_seed=None) -> bool:
        p = np.asarray(p, float)
        if p[2] < self.spec.min_z or np.hypot(*(p - self.spec.mount)[:2]) < self.spec.min_radius:
            return False
        return self.ik(p, q_seed) is not None

    def reach_envelope(self) -> dict:
        l1, l2 = self.spec.joints[2].origin_xyz[0], self.spec.tool_xyz[0]
        return {"max_reach": float(l1 + l2), "min_reach": float(abs(l1 - l2)),
                "shoulder_height": float(self.spec.joints[1].origin_xyz[2] + self.spec.mount[2])}


def segment_distance(p1, q1, p2, q2) -> float:
    """Minimum distance between segments [p1,q1] and [p2,q2] (Ericson, RTCD 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e <= eps:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > eps else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))
