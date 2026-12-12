import dataclasses

import numpy as np
import pytest

from exoarm.autonomy.goals import GoalInference
from exoarm.autonomy.planner import SharedAutonomyPlanner
from exoarm.core.types import CommandSource, RobotCommand as RC
from exoarm.safety.states import SafetyState
from exoarm.simulator.sim import ArmSimulator
from exoarm.system import ExoArmSystem


def active_system(**kw):
    s = ExoArmSystem(**kw)
    s.run(0.05)
    assert s.sup.arm() and s.sup.activate()
    return s


def test_sim_holds_posture_against_gravity(spec):
    sim = ArmSimulator(spec)
    sim.step_for(2.0)
    tel = sim.telemetry()
    assert np.max(np.abs(tel.joint.q - spec.home)) < np.radians(0.5)


def test_sim_fk_agrees_with_kinematics(spec, kin):
    sim = ArmSimulator(spec)
    for q in ([0.4, 0.9, -1.0], [-0.8, 0.3, -0.5]):
        sim.reset(np.array(q))
        assert np.allclose(sim.telemetry().ee_pos, kin.fk(q), atol=1e-6)


def test_sim_rejects_unverified_commands(spec, kin):
    s = active_system()
    cmd = s.executor.last_cmd
    forged = dataclasses.replace(cmd, seq=cmd.seq + 1000, q=(1.0, 1.0, -1.0))
    assert not s.sim.apply(forged)
    assert s.sim.rejected_commands >= 1


def test_actuator_side_timeout_holds(spec):
    s = active_system()
    s.manual(RC.MOVE_LEFT)
    s.run(0.3)
    q_before = s.sim.telemetry().joint.q.copy()
    for _ in range(100):           # host stops talking (no executor ticks), physics continues
        s.sim.step_for(0.01)
    tel = s.sim.telemetry()
    assert tel.extra["cmd_timed_out"]
    assert np.max(np.abs(tel.joint.qd)) < np.radians(1.0)
    assert np.max(np.abs(tel.joint.q - q_before)) < np.radians(10)


def test_render_offscreen(tmp_path, spec):
    sim = ArmSimulator(spec)
    img = sim.render(str(tmp_path / "f.png"), 320, 240)
    assert img.shape == (240, 320, 3) and img.std() > 5 and (tmp_path / "f.png").stat().st_size > 1000


def test_goal_inference_converges():
    gi = GoalInference()
    gi.set_goals({"a": np.array([0.3, 0.2, 0]), "b": np.array([0.3, -0.2, 0])})
    for _ in range(4):
        gi.observe(np.array([0.3, 0, 0.1]), np.array([0, 1.0, 0]))
    name, p = gi.best()
    assert name == "a" and p > 0.9


def test_planner_never_plans_stop(kin):
    with pytest.raises(ValueError):
        SharedAutonomyPlanner(kin).candidates(RC.STOP, kin.spec.home, 1.0)


@pytest.mark.parametrize("cmd,axis,sign", [(RC.MOVE_LEFT, 1, 1), (RC.MOVE_RIGHT, 1, -1), (RC.MOVE_UP, 2, 1),
                                           (RC.MOVE_DOWN, 2, -1)])
def test_directional_commands_move_end_effector(cmd, axis, sign):
    s = active_system()
    s.sim.reset(s.spec.home)
    s.planner.goals = GoalInference()          # no objects -> pure user command
    p0 = s.sim.telemetry().ee_pos.copy()
    s.telemetry.extra["objects"] = {}
    for _ in range(2):
        s.manual(cmd)
        s.run(1.0)
        s.telemetry.extra["objects"] = {}
    d = s.telemetry.ee_pos - p0
    assert sign * d[axis] > 0.03, d


def test_grasp_and_release_with_feedback():
    s = active_system()
    s.planner.goals.set_goals(s.sim.object_positions())
    s.planner.goals.log_post["block_red"] = 10.0
    s.manual(RC.GRASP)
    s.run(7.0)
    assert s.telemetry.holding_object == "block_red"
    kinds = [e.kind for e in s.recorder.events]
    assert "motion_complete" in kinds and "grasp" in kinds and "contact_force" in kinds
    s.manual(RC.RELEASE)
    s.run(4.0)
    assert s.telemetry.holding_object is None
    assert s.telemetry.joint.gripper > 0.8


def test_tracking_error_small_in_normal_motion():
    s = active_system()
    for c in (RC.MOVE_LEFT, RC.EXTEND, RC.MOVE_UP, RC.MOVE_RIGHT):
        s.manual(c)
        s.run(1.0)
    assert np.percentile(s.metrics.tracking_err_deg, 95) < 3.0
    assert s.sup.state is SafetyState.ACTIVE
