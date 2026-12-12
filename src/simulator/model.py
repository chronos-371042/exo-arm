"""Build the MuJoCo (MJCF) model of the arm from the same ArmSpec as kinematics/URDF.

Engine choice: MuJoCo (official arm64 macOS wheels, deterministic, fast, contact
model good enough for grasping; viewer via `mjpython` on macOS).
"""
from __future__ import annotations

import numpy as np

from exoarm.kinematics.arm import ArmSpec

DEFAULT_OBJECTS = (
    # Blocks are 7 cm tall: a 3-DOF arm has no wrist, so the gripper pitches down near the
    # table and needs objects tall enough for the fingers to overlap them above the table.
    {"name": "block_red", "type": "box", "size": [0.02, 0.02, 0.035], "pos": [0.32, 0.12, 0.035],
     "mass": 0.06, "rgba": [0.85, 0.2, 0.2, 1]},
    {"name": "block_blue", "type": "box", "size": [0.02, 0.02, 0.035], "pos": [0.30, -0.16, 0.035],
     "mass": 0.05, "rgba": [0.2, 0.35, 0.85, 1]},
    {"name": "can_green", "type": "cylinder", "size": [0.02, 0.03], "pos": [0.40, 0.0, 0.03],
     "mass": 0.07, "rgba": [0.2, 0.7, 0.3, 1]},
)


def _v(x) -> str:
    return " ".join(f"{float(a):.6g}" for a in np.atleast_1d(x))


def build_mjcf(spec: ArmSpec, objects=DEFAULT_OBJECTS, timestep: float = 0.002) -> str:
    j = spec.joints
    L, R, M = spec.link_lengths, spec.link_radii, spec.link_masses
    g = spec.gripper
    fl = float(g.get("finger_length", 0.05))
    stroke = float(g.get("stroke", 0.035))
    grip_force = float(g.get("max_force", 10.0))
    lg = L["gripper"]
    palm_front = lg - 0.5 * fl
    wmin = 0.004
    jl = lambda s: f'range="{s.lower:.6g} {s.upper:.6g}"'
    obj_xml = []
    for o in objects:
        sz = _v(o["size"])
        obj_xml.append(f'''
    <body name="{o['name']}" pos="{_v(o['pos'])}">
      <freejoint name="{o['name']}_free"/>
      <geom name="{o['name']}_geom" type="{o['type']}" size="{sz}" mass="{o['mass']}" rgba="{_v(o['rgba'])}"
            friction="1.2 0.02 0.001" condim="4" priority="1"/>
      <site name="{o['name']}_site" size="0.004"/>
    </body>''')
    return f'''<mujoco model="{spec.name}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <default>
    <joint damping="0.05" armature="0.02"/>
    <geom contype="1" conaffinity="1" friction="0.9 0.01 0.001" solref="0.004 1"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" rgb2="0.74 0.74 0.72" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
    <material name="arm" rgba="0.92 0.55 0.12 1"/>
    <material name="dark" rgba="0.2 0.2 0.22 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.6 1.2" dir="-0.2 0.5 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="table" type="plane" size="1 1 0.01" material="grid"/>
    <camera name="overview" pos="0.95 -0.85 0.75" xyaxes="0.67 0.74 0 -0.35 0.32 0.88"/>
    <body name="base" pos="{_v(spec.mount)}">
      <geom name="base_geom" type="cylinder" fromto="0 0 0 0 0 {spec.base_height:.6g}" size="{R.get('base', 0.04):.6g}" material="dark" mass="1"/>
      <body name="yaw_link" pos="{_v(j[0].origin_xyz)}">
        <joint name="{j[0].name}" type="hinge" axis="{_v(j[0].axis)}" {jl(j[0])}/>
        <geom name="yaw_geom" type="cylinder" fromto="0 0 {spec.base_height - 0.02:.6g} 0 0 {spec.base_height + 0.02:.6g}" size="{R.get('base', 0.04) * 1.05:.6g}" material="dark" mass="0.2" contype="0" conaffinity="0"/>
        <body name="upper_arm" pos="{_v(j[1].origin_xyz)}">
          <joint name="{j[1].name}" type="hinge" axis="{_v(j[1].axis)}" {jl(j[1])}/>
          <geom name="upper_arm_geom" type="capsule" fromto="0 0 0 {L['upper_arm']:.6g} 0 0" size="{R['upper_arm']:.6g}" material="arm" mass="{M.get('upper_arm', 0.3):.6g}"/>
          <body name="forearm" pos="{_v(j[2].origin_xyz)}">
            <joint name="{j[2].name}" type="hinge" axis="{_v(j[2].axis)}" {jl(j[2])}/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0 {L['forearm']:.6g} 0 0" size="{R['forearm']:.6g}" material="arm" mass="{M.get('forearm', 0.2):.6g}"/>
            <body name="gripper" pos="{L['forearm']:.6g} 0 0">
              <geom name="palm_geom" type="box" pos="{palm_front / 2:.6g} 0 0" size="{palm_front / 2:.6g} {wmin + stroke + 0.008:.6g} 0.014" material="dark" mass="{M.get('gripper', 0.1):.6g}"/>
              <site name="tool" pos="{lg:.6g} 0 0" size="0.006" rgba="0 1 0 0.6"/>
              <body name="finger_left" pos="{lg:.6g} {wmin:.6g} 0">
                <joint name="finger_left_joint" type="slide" axis="0 1 0" range="0 {stroke:.6g}" damping="2" armature="0.001"/>
                <geom name="finger_left_geom" type="box" pos="0 0.005 0" size="{fl / 2:.6g} 0.005 0.012" rgba="0.3 0.3 0.32 1" mass="0.02" friction="1.5 0.02 0.001" condim="4"/>
                <site name="pad_left" pos="0 0.0 0" size="{fl / 2:.6g} 0.001 0.012" type="box" rgba="1 1 0 0.3"/>
              </body>
              <body name="finger_right" pos="{lg:.6g} {-wmin:.6g} 0">
                <joint name="finger_right_joint" type="slide" axis="0 -1 0" range="0 {stroke:.6g}" damping="2" armature="0.001"/>
                <geom name="finger_right_geom" type="box" pos="0 -0.005 0" size="{fl / 2:.6g} 0.005 0.012" rgba="0.3 0.3 0.32 1" mass="0.02" friction="1.5 0.02 0.001" condim="4"/>
                <site name="pad_right" pos="0 0.0 0" size="{fl / 2:.6g} 0.001 0.012" type="box" rgba="1 1 0 0.3"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>{''.join(obj_xml)}
  </worldbody>
  <contact>
    <exclude body1="base" body2="upper_arm"/>
    <exclude body1="gripper" body2="finger_left"/>
    <exclude body1="gripper" body2="finger_right"/>
    <exclude body1="finger_left" body2="finger_right"/>
  </contact>
  <actuator>
    <motor name="m_{j[0].name}" joint="{j[0].name}" ctrlrange="{-j[0].torque_max:.6g} {j[0].torque_max:.6g}"/>
    <motor name="m_{j[1].name}" joint="{j[1].name}" ctrlrange="{-j[1].torque_max:.6g} {j[1].torque_max:.6g}"/>
    <motor name="m_{j[2].name}" joint="{j[2].name}" ctrlrange="{-j[2].torque_max:.6g} {j[2].torque_max:.6g}"/>
    <position name="grip_left" joint="finger_left_joint" kp="400" kv="8" ctrlrange="0 {stroke:.6g}" forcerange="{-grip_force:.6g} {grip_force:.6g}"/>
    <position name="grip_right" joint="finger_right_joint" kp="400" kv="8" ctrlrange="0 {stroke:.6g}" forcerange="{-grip_force:.6g} {grip_force:.6g}"/>
  </actuator>
  <sensor>
    <jointpos name="q0" joint="{j[0].name}"/><jointpos name="q1" joint="{j[1].name}"/><jointpos name="q2" joint="{j[2].name}"/>
    <jointvel name="qd0" joint="{j[0].name}"/><jointvel name="qd1" joint="{j[1].name}"/><jointvel name="qd2" joint="{j[2].name}"/>
    <actuatorfrc name="tau0" actuator="m_{j[0].name}"/><actuatorfrc name="tau1" actuator="m_{j[1].name}"/><actuatorfrc name="tau2" actuator="m_{j[2].name}"/>
    <touch name="touch_left" site="pad_left"/><touch name="touch_right" site="pad_right"/>
    <framepos name="tool_pos" objtype="site" objname="tool"/>
  </sensor>
</mujoco>'''
