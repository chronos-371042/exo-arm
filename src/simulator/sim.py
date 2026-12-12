"""MuJoCo arm simulator with a simulated joint-servo controller and fault injection.

Physics at 500 Hz. The embedded "firmware" controller mirrors what a real servo
board would do: PD position control + model-based gravity/bias feed-forward,
torque saturation, and an actuator-side command timeout (hold position when
commands stop arriving). Commands are accepted only if the supervisor's
CommandVerifier validates them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from exoarm.core.types import JointState, Telemetry
from exoarm.kinematics.arm import ArmSpec
from exoarm.simulator.model import DEFAULT_OBJECTS, build_mjcf


@dataclass
class ServoGains:
    kp: tuple[float, ...] = (60.0, 90.0, 50.0)
    kd: tuple[float, ...] = (4.0, 6.0, 3.0)


@dataclass
class FaultState:
    stuck_joint: int | None = None
    weak_motor: dict[int, float] = field(default_factory=dict)   # joint -> torque scale
    encoder_noise_rad: float = 0.0
    encoder_nan: bool = False
    telemetry_drop: bool = False
    encoder_offset: dict[int, float] = field(default_factory=dict)


class ArmSimulator:
    def __init__(self, spec: ArmSpec, objects=DEFAULT_OBJECTS, gains: ServoGains | None = None,
                 verifier=None, seed: int = 0):
        self.spec = spec
        self.xml = build_mjcf(spec, objects)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.gains = gains or ServoGains()
        self.verifier = verifier
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.name) for j in spec.joints]
        self.qadr = np.array([m.jnt_qposadr[i] for i in self.jid])
        self.dadr = np.array([m.jnt_dofadr[i] for i in self.jid])
        self.finger_q = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                         for n in ("finger_left_joint", "finger_right_joint")]
        self.stroke = float(spec.gripper.get("stroke", 0.035))
        self.tau_max = np.array([j.torque_max for j in spec.joints])
        self.objects = [o["name"] for o in objects]
        self.obj_body = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.objects}
        self.obj_geom = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_geom"): n for n in self.objects}
        self.finger_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n): side
                             for n, side in (("finger_left_geom", "L"), ("finger_right_geom", "R"))}
        self.arm_geoms = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n): n for n in
                          ("base_geom", "upper_arm_geom", "forearm_geom", "palm_geom", "finger_left_geom",
                           "finger_right_geom")}
        self.faults = FaultState()
        self.rejected_commands = 0
        self.accepted_commands = 0
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, q=None, gripper: float = 1.0) -> None:
        mujoco.mj_resetData(self.model, self.data)
        q = self.spec.home if q is None else np.asarray(q, float)
        self.data.qpos[self.qadr] = q
        for a in self.finger_q:
            self.data.qpos[a] = gripper * self.stroke
        mujoco.mj_forward(self.model, self.data)
        self.q_cmd = q.copy()
        self.qd_cmd = np.zeros(self.spec.n)
        self.grip_cmd = gripper
        self.cmd_expires = np.inf
        self.timed_out = False
        self.obj_rest_z = {n: float(self.data.xpos[b][2]) for n, b in self.obj_body.items()}

    @property
    def time(self) -> float:
        return float(self.data.time)

    # --------------------------------------------------------------- commands
    def apply(self, cmd, now_t: float | None = None) -> bool:
        """Accept a SafeCommand (verified) as the new servo setpoint."""
        if self.verifier is None or not self.verifier.verify(cmd, now_t):
            self.rejected_commands += 1
            return False
        self.q_cmd = np.array(cmd.q, float)
        self.qd_cmd = np.array(cmd.qd, float)
        self.grip_cmd = float(np.clip(cmd.gripper, 0.0, 1.0))
        self.cmd_expires = self.time + (cmd.expires - cmd.t)
        self.timed_out = False
        self.accepted_commands += 1
        return True

    # ------------------------------------------------------------------- step
    def step(self, n: int = 1) -> None:
        m, d = self.model, self.data
        for _ in range(n):
            q = d.qpos[self.qadr]
            qd = d.qvel[self.dadr]
            if self.time > self.cmd_expires and not self.timed_out:
                # actuator-side watchdog: hold where we are, zero velocity
                self.timed_out = True
                self.q_cmd, self.qd_cmd = q.copy(), np.zeros_like(q)
            kp, kd = np.array(self.gains.kp), np.array(self.gains.kd)
            bias = d.qfrc_bias[self.dadr]
            tau = kp * (self.q_cmd - q) + kd * (self.qd_cmd - qd) + bias
            lim = self.tau_max.copy()
            for jn, sc in self.faults.weak_motor.items():
                lim[jn] *= sc
            d.ctrl[:3] = np.clip(tau, -lim, lim)
            g = self.grip_cmd * self.stroke
            d.ctrl[3] = g
            d.ctrl[4] = g
            if self.faults.stuck_joint is not None:
                k = self.faults.stuck_joint
                d.qvel[self.dadr[k]] = 0.0
                d.qpos[self.qadr[k]] = self._stuck_q
            mujoco.mj_step(m, d)

    def step_for(self, seconds: float) -> None:
        self.step(max(1, int(round(seconds / self.model.opt.timestep))))

    # ------------------------------------------------------------- telemetry
    def telemetry(self) -> Telemetry | None:
        if self.faults.telemetry_drop:
            return None
        d = self.data
        q = d.qpos[self.qadr].copy()
        qd = d.qvel[self.dadr].copy()
        if self.faults.encoder_noise_rad:
            q += self.rng.normal(0, self.faults.encoder_noise_rad, q.shape)
        for k, off in self.faults.encoder_offset.items():
            q[k] += off
        if self.faults.encoder_nan:
            q[0] = np.nan
        grip = float(np.mean([d.qpos[a] for a in self.finger_q]) / self.stroke)
        contacts = self.finger_contacts()
        held = None
        for name, sides in contacts.items():
            if sides == {"L", "R"} and d.xpos[self.obj_body[name]][2] > self.obj_rest_z[name] + 0.01:
                held = name
        return Telemetry(
            joint=JointState(q=q, qd=qd, gripper=grip, timestamp=self.time, torque=d.ctrl[:3].copy()),
            grasp_contact=any(s == {"L", "R"} for s in contacts.values()), holding_object=held,
            ee_pos=d.site("tool").xpos.copy(),
            extra={"touch": (float(d.sensor("touch_left").data[0]), float(d.sensor("touch_right").data[0])),
                   "objects": self.object_positions(), "self_contacts": self.self_contacts(),
                   "cmd_timed_out": self.timed_out})

    def finger_contacts(self) -> dict[str, set]:
        out: dict[str, set] = {}
        for c in self.data.contact[: self.data.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.finger_geoms and b in self.obj_geom:
                    out.setdefault(self.obj_geom[b], set()).add(self.finger_geoms[a])
        return out

    def self_contacts(self) -> list[tuple[str, str]]:
        pairs = []
        for c in self.data.contact[: self.data.ncon]:
            if c.geom1 in self.arm_geoms and c.geom2 in self.arm_geoms:
                pairs.append((self.arm_geoms[c.geom1], self.arm_geoms[c.geom2]))
        return pairs

    def object_positions(self) -> dict[str, np.ndarray]:
        return {n: self.data.xpos[b].copy() for n, b in self.obj_body.items()}

    # ----------------------------------------------------------- fault inject
    def inject(self, kind: str, **kw) -> None:
        f = self.faults
        if kind == "stuck_joint":
            f.stuck_joint = kw.get("joint", 1)
            self._stuck_q = float(self.data.qpos[self.qadr[f.stuck_joint]])
        elif kind == "weak_motor":
            f.weak_motor[kw.get("joint", 1)] = kw.get("scale", 0.1)
        elif kind == "encoder_noise":
            f.encoder_noise_rad = kw.get("sigma", np.radians(2))
        elif kind == "encoder_nan":
            f.encoder_nan = True
        elif kind == "encoder_offset":
            f.encoder_offset[kw.get("joint", 0)] = kw.get("offset", np.radians(30))
        elif kind == "telemetry_drop":
            f.telemetry_drop = True
        elif kind == "push":
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, kw.get("body", "forearm"))
            self.data.xfrc_applied[body, :3] = kw.get("force", [0, 0, -30])
        elif kind == "clear":
            self.faults = FaultState()
            self.data.xfrc_applied[:] = 0
        else:
            raise ValueError(kind)

    # --------------------------------------------------------------- render
    def render(self, path: str | None = None, width: int = 960, height: int = 720, camera: str = "overview"):
        r = mujoco.Renderer(self.model, height, width)
        try:
            r.update_scene(self.data, camera=camera)
            img = r.render()
        finally:
            r.close()
        if path:
            _write_png(path, img)
        return img


def _write_png(path: str, img: np.ndarray) -> None:
    import struct
    import zlib
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, data):
        c = struct.pack(">I", len(data)) + t + data
        return c + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)
