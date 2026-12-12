import numpy as np
import pytest

from exoarm.core.config import load_config
from exoarm.kinematics.arm import ArmKinematics, ArmSpec, segment_distance
from exoarm.kinematics.trajectory import JointTrajectory, PathTrajectory, SetpointLimiter, cartesian_line
from exoarm.kinematics.urdf import from_urdf, to_urdf


def test_fk_matches_closed_form(spec, kin):
    h, l1 = spec.base_height, spec.link_lengths["upper_arm"]
    l2 = spec.link_lengths["forearm"] + spec.link_lengths["gripper"]
    for q in np.random.default_rng(1).uniform(spec.lower, spec.upper, (50, 3)):
        r = l1 * np.cos(q[1]) + l2 * np.cos(q[1] + q[2])
        z = h + l1 * np.sin(q[1]) + l2 * np.sin(q[1] + q[2])
        assert np.allclose(kin.fk(q), [r * np.cos(q[0]), r * np.sin(q[0]), z], atol=1e-12)


def test_jacobian_matches_finite_difference(spec, kin):
    q = np.array([0.3, 0.8, -1.1])
    J = kin.jacobian(q)
    eps = 1e-6
    Jn = np.column_stack([(kin.fk(q + eps * e) - kin.fk(q - eps * e)) / (2 * eps) for e in np.eye(3)])
    assert np.allclose(J, Jn, atol=1e-6)


def test_ik_roundtrip_and_limits(spec, kin):
    rng = np.random.default_rng(2)
    n = 0
    for q in rng.uniform(spec.lower, spec.upper, (400, 3)):
        if kin.self_collision(q):
            continue
        sol = kin.ik(kin.fk(q), q)
        assert sol is not None
        assert np.linalg.norm(kin.fk(sol) - kin.fk(q)) < 1e-9
        assert kin.within_limits(sol)
        n += 1
    assert n > 200


def test_numeric_ik_agrees(kin, spec):
    p = kin.fk(np.array([0.2, 0.7, -0.9]))
    q = kin.ik_numeric(p, spec.home)
    assert q is not None and np.linalg.norm(kin.fk(q) - p) < 1e-5


def test_unreachable_returns_none(kin):
    assert kin.ik(np.array([2.0, 0, 0.1])) is None
    assert not kin.is_reachable(np.array([0.3, 0, -0.05]))     # below table


def test_singularity_detected(kin):
    assert kin.near_singular(np.array([0.0, 0.5, 0.0]))         # elbow straight
    assert not kin.near_singular(np.array([0.0, 0.8, -1.2]))


def test_self_collision_detected(kin):
    # within the configured limits the elbow cannot fold the gripper onto the upper arm,
    # so verify detection on a variant with a wider elbow range
    cfg = load_config()
    cfg["arm"]["joints"][2].update(lower_deg=-178, upper_deg=178)
    k = ArmKinematics(ArmSpec.from_config(cfg))
    folded = np.array([0.0, 0.6, 3.0])
    assert k.collision_distances(folded)["upper_arm-gripper"] < 0
    assert k.self_collision(folded)
    assert kin.self_collision(np.array([0.0, -0.35, -2.5]))     # forearm driven into the table
    assert not kin.self_collision(kin.spec.home)


def test_segment_distance():
    assert segment_distance(np.zeros(3), np.array([1, 0, 0.]), np.array([0, 1, 0.]), np.array([1, 1, 0.])) == pytest.approx(1)
    assert segment_distance(np.zeros(3), np.array([1, 0, 0.]), np.array([0.5, -1, 0.]), np.array([0.5, 1, 0.])) == pytest.approx(0)


def test_urdf_roundtrip_preserves_kinematics(spec, kin):
    xml = to_urdf(spec)
    assert "<robot" in xml and "base_yaw" in xml
    k2 = ArmKinematics(from_urdf(xml, spec))
    for q in np.random.default_rng(3).uniform(spec.lower, spec.upper, (30, 3)):
        assert np.allclose(kin.fk(q), k2.fk(q), atol=1e-6)
    assert np.allclose(k2.spec.lower, spec.lower, atol=1e-5)


def test_config_change_changes_machine():
    cfg = load_config(overrides={"arm": {"links": {"upper_arm": {"length": 0.4}}}})
    k = ArmKinematics(ArmSpec.from_config(cfg))
    assert k.reach_envelope()["max_reach"] == pytest.approx(0.4 + 0.22 + 0.09)


def test_joint_trajectory_respects_limits(spec):
    tr = JointTrajectory(spec.home, np.array([1.0, 0.2, -0.3]), spec.vmax, spec.amax)
    ts = np.linspace(0, tr.duration, 400)
    Q = np.array([tr.sample(t)[0] for t in ts])
    V = np.array([tr.sample(t)[1] for t in ts])
    A = np.array([tr.sample(t)[2] for t in ts])
    assert np.allclose(Q[-1], [1.0, 0.2, -0.3])
    assert np.all(np.abs(V) <= spec.vmax + 1e-9) and np.all(np.abs(A) <= spec.amax + 1e-9)


def test_cartesian_line_is_straight_and_bounded(spec, kin):
    p0 = kin.fk(spec.home)
    Q = cartesian_line(kin, spec.home, p0 + np.array([0.08, 0.05, -0.03]))
    assert Q is not None
    P = np.array([kin.fk(q) for q in Q])
    d = (p0 + np.array([0.08, 0.05, -0.03])) - p0
    off = np.linalg.norm(np.cross(P - p0, d / np.linalg.norm(d)), axis=1)
    assert off.max() < 1e-6
    tr = PathTrajectory(Q, spec.vmax, spec.amax)
    dt = 0.002
    qs = np.array([tr.sample(t)[0] for t in np.arange(0, tr.duration + dt, dt)])
    v = np.abs(np.diff(qs, axis=0)) / dt
    assert np.all(v <= spec.vmax * 1.05)


def test_setpoint_limiter_bounds_and_stop(spec):
    lim = SetpointLimiter(np.zeros(3), spec.vmax, spec.amax)
    dt = 0.01
    vs = []
    for _ in range(300):
        _, v = lim.step(np.array([1.0, -1.0, 0.5]), dt)
        vs.append(v)
    vs = np.array(vs)
    assert np.all(np.abs(vs) <= spec.vmax + 1e-9)
    dv = np.abs(np.diff(vs, axis=0))
    # strict bound everywhere except the single arrival step, where the remaining error is
    # smaller than one step and velocity snaps to zero (bounded by 2·amax·dt; documented)
    assert np.all(dv <= 2 * spec.amax * dt + 1e-9)
    assert (dv > spec.amax * dt + 1e-9).sum() <= 3          # at most one arrival snap per joint
    lim.v = spec.vmax.copy()
    for _ in range(200):
        _, v = lim.stop(dt)
    assert np.allclose(v, 0)
