"""URDF export/import for the arm.

`to_urdf` writes the machine described by configs/arm.yaml as URDF (links with
capsule-like cylinder collision geometry, revolute joints with limits, a fixed
tool frame and two prismatic gripper fingers). `from_urdf` parses a URDF back into
an ArmSpec (serial revolute chain), so an external arm can be described by URDF.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from exoarm.kinematics.arm import ArmSpec, JointSpec


def _f(v) -> str:
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def to_urdf(spec: ArmSpec) -> str:
    robot = ET.Element("robot", name=spec.name)
    R, M, L = spec.link_radii, spec.link_masses, spec.link_lengths

    def link(name, length=None, radius=None, mass=0.1, along="z"):
        el = ET.SubElement(robot, "link", name=name)
        if length:
            for tag in ("visual", "collision"):
                g = ET.SubElement(el, tag)
                rpy = "0 1.5707963 0" if along == "x" else "0 0 0"
                xyz = f"{length / 2:.6g} 0 0" if along == "x" else f"0 0 {length / 2:.6g}"
                ET.SubElement(g, "origin", xyz=xyz, rpy=rpy)
                geo = ET.SubElement(g, "geometry")
                ET.SubElement(geo, "cylinder", radius=f"{radius:.6g}", length=f"{length:.6g}")
            inertial = ET.SubElement(el, "inertial")
            ET.SubElement(inertial, "origin", xyz=(f"{length / 2:.6g} 0 0" if along == "x" else f"0 0 {length / 2:.6g}"))
            ET.SubElement(inertial, "mass", value=f"{mass:.6g}")
            i = mass * (3 * radius ** 2 + length ** 2) / 12
            ET.SubElement(inertial, "inertia", ixx=f"{i:.6g}", iyy=f"{i:.6g}", izz=f"{mass * radius ** 2 / 2:.6g}",
                          ixy="0", ixz="0", iyz="0")
        return el

    link("base_link", spec.base_height, R.get("base", 0.04), 1.0, "z")
    names = ["yaw_link", "upper_arm_link", "forearm_link"]
    geoms = [(None, None, 0.2), (L["upper_arm"], R["upper_arm"], M.get("upper_arm", 0.3)),
             (L["forearm"], R["forearm"], M.get("forearm", 0.2))]
    parent = "base_link"
    for j, nm, (ln, rd, ms) in zip(spec.joints, names, geoms):
        link(nm, ln, rd, ms, "x")
        jt = ET.SubElement(robot, "joint", name=j.name, type="revolute")
        ET.SubElement(jt, "parent", link=parent)
        ET.SubElement(jt, "child", link=nm)
        ET.SubElement(jt, "origin", xyz=_f(j.origin_xyz), rpy=_f(j.origin_rpy))
        ET.SubElement(jt, "axis", xyz=_f(j.axis))
        ET.SubElement(jt, "limit", lower=f"{j.lower:.6g}", upper=f"{j.upper:.6g}",
                      velocity=f"{j.vmax:.6g}", effort=f"{j.torque_max:.6g}")
        parent = nm
    # gripper body fixed at wrist, tool frame at grasp centre
    link("gripper_link", L["gripper"], R["gripper"], M.get("gripper", 0.1), "x")
    fj = ET.SubElement(robot, "joint", name="wrist_fixed", type="fixed")
    ET.SubElement(fj, "parent", link=parent)
    ET.SubElement(fj, "child", link="gripper_link")
    ET.SubElement(fj, "origin", xyz=f"{L['forearm']:.6g} 0 0", rpy="0 0 0")
    ET.SubElement(robot, "link", name="tool_frame")
    tj = ET.SubElement(robot, "joint", name="tool_fixed", type="fixed")
    ET.SubElement(tj, "parent", link="gripper_link")
    ET.SubElement(tj, "child", link="tool_frame")
    ET.SubElement(tj, "origin", xyz=f"{L['gripper']:.6g} 0 0", rpy="0 0 0")
    stroke = spec.gripper.get("stroke", 0.03)
    for side, sgn in (("left", 1), ("right", -1)):
        ET.SubElement(robot, "link", name=f"finger_{side}")
        fj = ET.SubElement(robot, "joint", name=f"finger_{side}_joint", type="prismatic")
        ET.SubElement(fj, "parent", link="gripper_link")
        ET.SubElement(fj, "child", link=f"finger_{side}")
        ET.SubElement(fj, "origin", xyz=f"{L['gripper']:.6g} 0 0", rpy="0 0 0")
        ET.SubElement(fj, "axis", xyz=f"0 {sgn} 0")
        ET.SubElement(fj, "limit", lower="0", upper=f"{stroke:.6g}", velocity=f"{spec.gripper.get('speed', 0.05):.6g}",
                      effort=f"{spec.gripper.get('max_force', 10):.6g}")
    ET.indent(robot)
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode")


def from_urdf(xml: str, base_spec: ArmSpec | None = None, tool_link: str = "tool_frame") -> ArmSpec:
    """Parse the revolute chain base -> tool_link. Velocity limits from <limit velocity>;
    acceleration limits are not part of URDF and are taken from base_spec (or 4×vmax)."""
    root = ET.fromstring(xml)
    joints = {j.get("name"): j for j in root.findall("joint")}
    by_child = {j.find("child").get("link"): j for j in joints.values()}
    chain, link = [], tool_link
    while link in by_child:
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    chain.reverse()
    specs, fixed = [], np.eye(4)
    from exoarm.kinematics.arm import rpy_matrix, transform
    pending = np.eye(4)
    for j in chain:
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0").split())]) if o is not None else np.zeros(3)
        rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0").split())]) if o is not None else np.zeros(3)
        T = pending @ transform(rpy_matrix(rpy), xyz)
        if j.get("type") == "fixed":
            pending = T
            continue
        if j.get("type") not in ("revolute", "continuous"):
            raise ValueError(f"unsupported joint type {j.get('type')} in chain")
        lim = j.find("limit")
        axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        vmax = float(lim.get("velocity", 1.0)) if lim is not None else 1.0
        prev = next((s for s in (base_spec.joints if base_spec else []) if s.name == j.get("name")), None)
        rpy_out = np.array([np.arctan2(T[2, 1], T[2, 2]), -np.arcsin(np.clip(T[2, 0], -1, 1)),
                            np.arctan2(T[1, 0], T[0, 0])])
        specs.append(JointSpec(
            name=j.get("name"), axis=axis, origin_xyz=T[:3, 3].copy(), origin_rpy=rpy_out,
            lower=float(lim.get("lower", -np.pi)) if lim is not None else -np.pi,
            upper=float(lim.get("upper", np.pi)) if lim is not None else np.pi,
            vmax=vmax, amax=prev.amax if prev else 4 * vmax,
            torque_max=float(lim.get("effort", 5.0)) if lim is not None else 5.0))
        pending = np.eye(4)
    tool = pending[:3, 3].copy()
    if base_spec is None:
        raise ValueError("base_spec required for link geometry / gripper parameters")
    s = base_spec
    return ArmSpec(s.name, specs, tool, s.mount, s.base_height, s.link_lengths, s.link_radii, s.link_masses,
                   s.gripper, s.home, s.min_z, s.min_radius, s.collision_margin, s.manipulability_min)
