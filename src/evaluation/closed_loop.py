"""Closed-loop evaluation in simulation (SYNTHETIC signals + MuJoCo arm).

Measures control-side quantities that do not depend on real-EEG decoding quality:
control latency, motion-onset latency, trajectory tracking error, stop response
time, fault detection times, per-cycle compute time, CPU and memory. Decoding
figures from this module are on synthetic data and are labelled as such.
"""
from __future__ import annotations

import collections
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import psutil

from exoarm.calibration.dataset import epochs_from_recordings
from exoarm.calibration.profile import train_profile
from exoarm.calibration.protocol import CalibrationProtocol, ProtocolConfig
from exoarm.core.clock import VirtualClock
from exoarm.core.types import CommandSource, Intent, RobotCommand as RC
from exoarm.decoder.online import DecoderConfig, OnlineDecoder
from exoarm.safety.states import SafetyState
from exoarm.signal.synthetic import SyntheticConfig, SyntheticMISource
from exoarm.system import ExoArmSystem
from exoarm.transport.base import FaultInjectingTransport

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
INTENT_TO_DIR = {Intent.LEFT_HAND: RC.MOVE_LEFT, Intent.RIGHT_HAND: RC.MOVE_RIGHT}


def synthetic_profile(seed: int = 11, trials: int = 15, pipeline: str = "tangent_space_lr"):
    clk = VirtualClock()
    proto = CalibrationProtocol(ProtocolConfig(trials_per_class=trials, seed=seed))
    names = {i.value for i in Intent}
    src = SyntheticMISource(SyntheticConfig(seed=seed, blink_rate_hz=0.1), clock=clk,
                            schedule=lambda t: Intent(proto.label_at(t)) if proto.label_at(t) in names else Intent.REST)
    src.start()
    rec = proto.run(src, clk.advance, f"synthetic-{seed}", "s1")
    es = epochs_from_recordings([rec], ("rest", "left_hand", "right_hand"), step_s=0.5)
    return train_profile(es, f"synthetic-{seed}", pipeline, validate=True)


def _reason_key(r: str | None) -> str:
    """Group reject reasons: 'low confidence 0.61' -> 'low confidence', 'quality: emg ...' -> 'quality'."""
    r = (r or "").split(":")[0].split(" (")[0]
    return re.sub(r"\s*[-+]?\d[\d.]*", "", r).strip() or "unspecified"


def bci_session(profile, seconds: float = 180.0, seed: int = 11, artefacts: bool = True,
                session: int = 0, run: int = 1, operator_reactivate: bool = True,
                adapt_s: float = 0.0) -> dict:
    """Random schedule of rest / left / right imagery blocks (6-10 s) with spontaneous artefacts.

    adapt_s > 0: the session starts with an instructed-rest baseline of that length, used for
    unlabelled Riemannian re-centering (adaptive profiles only); the system stays READY meanwhile."""
    rng = np.random.default_rng(seed + 1)
    t_adapt = 3.0 + (3.0 * adapt_s if adapt_s > 0 else 0.0)        # generous upper bound on baseline time
    blocks, t = [], t_adapt + 4.0
    while t < t_adapt + seconds + 1.0:
        d = float(rng.uniform(6, 10))
        blocks.append((t, t + d, [Intent.REST, Intent.LEFT_HAND, Intent.RIGHT_HAND][rng.integers(3)]))
        t += d

    def sched(tt):
        for a, b, it in blocks:
            if a <= tt < b:
                return it
        return Intent.REST

    s = ExoArmSystem()
    s.planner.goals.set_goals({})
    src = SyntheticMISource(SyntheticConfig(seed=seed, session=session, run=run, blink_rate_hz=0.1 if artefacts else 0,
                                            emg_rate_hz=0.03 if artefacts else 0), schedule=sched, clock=s.clock)
    src.start()
    dec = OnlineDecoder(profile, src, DecoderConfig())
    s.attach_decoder(dec)
    s.run(3.0)
    adaptation = None
    if adapt_s > 0:
        dec.begin_adaptation(adapt_s)
        while dec.adapting and s.clock() < t_adapt:
            s.run(0.25)
        adaptation = {k: v for k, v in dec.adaptation.items() if k in ("state", "n_windows", "seconds")}
        adaptation["duration_s"] = round(s.clock() - 3.0, 2)
        if dec.adapting:                     # failed: stay READY, report honestly
            adaptation["state"] = "failed"
        s.run(max(0.0, t_adapt - s.clock()))
    t_armed = s.clock()
    s.sup.arm()
    s.sup.activate()
    proc = psutil.Process(os.getpid())
    proc.cpu_percent(None)
    # Simulated operator: the system never resumes by itself after a quality pause. The operator
    # re-activates deliberately once the last 3 s of decoder output had no quality/stream rejection.
    # Every re-activation is an explicit, logged operator action and is counted in the result.
    reactivations: list[float] = []

    def operator(sys_: ExoArmSystem) -> None:
        if not operator_reactivate or sys_.sup.state is not SafetyState.READY:
            return
        t = sys_.clock()
        recent = [e for e in sys_.metrics.intents if e.timestamp >= t - 3.0]
        if len(recent) >= 10 and not any(_reason_key(e.reject_reason) in ("quality", "stream") for e in recent):
            if sys_.sup.activate(reason="operator re-activation after quality recovered"):
                reactivations.append(round(t, 2))

    w0 = time.perf_counter()
    s.run(seconds, on_step=operator)
    wall = time.perf_counter() - w0
    cpu = proc.cpu_percent(None)
    # ground-truth comparison for accepted BCI commands
    ok = wrong = during_rest = 0
    for tc, cmd, srcx, acc in s.metrics.commands:
        if srcx is not CommandSource.BCI or not acc:
            continue
        truth = sched(tc - 0.0)
        if truth is Intent.REST:
            during_rest += 1
        elif INTENT_TO_DIR.get(truth) is cmd:
            ok += 1
        else:
            wrong += 1
    rest_min = sum(b - a for a, b, it in blocks if it is Intent.REST) / 60
    est = [e for e in s.metrics.intents if e.timestamp >= t_armed]      # scored period only
    m = s.metrics
    return {
        "origin": "synthetic", "duration_s": seconds, "session": session, "run": run,
        "pipeline": profile.meta.pipeline, "adaptation": adaptation,
        "reject_reasons": dict(collections.Counter(_reason_key(e.reject_reason) for e in est if e.rejected)),
        "state_transitions": [(round(tr.t, 2), tr.src.value, tr.dst.value, tr.reason)
                              for tr in s.sup.sm.history],
        "decisions": len(est), "rejection_rate": float(np.mean([e.rejected for e in est])),
        "decoder_latency_ms_mean": 1000 * float(np.mean([e.latency_s for e in est])),
        "decoder_latency_ms_p95": 1000 * float(np.percentile([e.latency_s for e in est], 95)),
        "bci_commands_correct": ok, "bci_commands_wrong_direction": wrong, "bci_commands_during_rest": during_rest,
        "false_actions_in_rest_per_min": during_rest / max(rest_min, 1e-9),
        "control_latency_ms_mean": 1000 * float(np.mean(m.control_latency)) if m.control_latency else None,
        "control_latency_ms_max": 1000 * float(np.max(m.control_latency)) if m.control_latency else None,
        "motion_onset_latency_ms_mean": 1000 * float(np.mean(m.onset_latency)) if m.onset_latency else None,
        "tracking_error_deg_mean": float(np.mean(m.tracking_err_deg)) if m.tracking_err_deg else None,
        "tracking_error_deg_p99": float(np.percentile(m.tracking_err_deg, 99)) if m.tracking_err_deg else None,
        "ee_tracking_error_mm_p99": 1000 * float(np.percentile(m.ee_err_m, 99)) if m.ee_err_m else None,
        "loop_compute_ms_mean": 1000 * float(np.mean(m.loop_time_s)),
        "loop_compute_ms_p99": 1000 * float(np.percentile(m.loop_time_s, 99)),
        "realtime_factor": seconds / wall,
        "cpu_percent_one_core": cpu, "rss_mb": proc.memory_info().rss / 2 ** 20,
        "final_state": s.sup.state.value,
        "operator_reactivations": reactivations,
    }


def _stop_trial(s: ExoArmSystem, t_before: float) -> dict:
    s.run(t_before)
    v0 = float(np.degrees(np.max(np.abs(s.telemetry.joint.qd))))
    q_press = np.asarray(s.telemetry.joint.q, float).copy()
    s.press_stop()
    s.run(1.5)
    st = s.metrics.stops[-1] if s.metrics.stops else {}
    dist = float(np.degrees(np.max(np.abs(np.asarray(s.telemetry.joint.q) - q_press))))
    return {"speed_at_stop_deg_s": v0, "stop_distance_deg": dist, **{k2: st.get(k2) for k2 in ("t_first_stop_cmd", "t_cmd_zero", "t_still")},
            "state": s.sup.state.value}


def _fast_move(s: ExoArmSystem, sign: float) -> bool:
    """A long sweep (~100 deg base yaw) planned at full joint speed through the normal
    planner -> authorize_plan -> executor path (manual source)."""
    from exoarm.autonomy.planner import ActionCandidate, Waypoint
    q0 = np.asarray(s.telemetry.joint.q, float)
    p0 = s.kin.fk(q0)
    a = np.radians(100.0) * sign
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    cand = ActionCandidate(RC.MOVE_LEFT if sign > 0 else RC.MOVE_RIGHT, [Waypoint(R @ p0, 1.0, "sweep")])
    plan = s.planner.plan(cand, q0, 1.0, vmax_scale=1.0)
    if plan is None:
        return False
    s.sup.manual_input()
    ok, _ = s.executor.submit(plan, CommandSource.MANUAL)
    return ok


def _summ(res: list[dict]) -> dict:
    arr = lambda k: np.array([r[k] for r in res if r[k] is not None], float)  # noqa: E731
    v = arr("speed_at_stop_deg_s")
    return {"n": len(res),
            "speed_at_stop_deg_s": {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())},
            "first_stop_command_ms_max": 1000 * float(arr("t_first_stop_cmd").max()),
            "commanded_zero_velocity_ms_mean": 1000 * float(arr("t_cmd_zero").mean()),
            "commanded_zero_velocity_ms_max": 1000 * float(arr("t_cmd_zero").max()),
            "arm_still_ms_mean": 1000 * float(arr("t_still").mean()),
            "arm_still_ms_max": 1000 * float(arr("t_still").max()),
            "stop_distance_deg_max": float(arr("stop_distance_deg").max()),
            "all_latched_estop": all(r["state"] == "ESTOP" for r in res)}


def stop_campaign(n: int = 20, seed: int = 0) -> dict:
    """Stop-input response. 'task' trials stop ordinary planner motions (steps, grasp approach);
    'fast' trials stop a full-speed ~100 deg sweep at random times."""
    rng = np.random.default_rng(seed)
    task, fast = [], []
    for k in range(n):
        s = ExoArmSystem()
        s.planner.goals.set_goals({})
        s.run(0.05)
        s.sup.arm(); s.sup.activate()
        # GRASP = long approach motion, so the stop hits the arm at a range of speeds
        s.manual([RC.GRASP, RC.MOVE_LEFT, RC.GRASP, RC.EXTEND][k % 4])
        task.append(_stop_trial(s, float(rng.uniform(0.2, 1.2))))
    for k in range(n):
        s = ExoArmSystem()
        s.planner.goals.set_goals({})
        s.run(0.05)
        s.sup.arm(); s.sup.activate()
        if not _fast_move(s, 1.0 if k % 2 else -1.0):
            raise RuntimeError("fast sweep could not be planned")
        fast.append(_stop_trial(s, float(rng.uniform(0.3, 1.5))))
    out = {"task_motions": _summ(task), "fast_sweeps": _summ(fast), "trials": {"task": task, "fast": fast}}
    out["all_latched_estop"] = out["task_motions"]["all_latched_estop"] and out["fast_sweeps"]["all_latched_estop"]
    return out


def fault_campaign() -> list[dict]:
    """Inject each fault during motion; record detection time, resulting state, auto-restart check."""
    cases = [("stuck_joint", {"joint": 0}), ("weak_motor", {"joint": 1, "scale": 0.02}),
             ("encoder_nan", {}), ("encoder_offset", {"joint": 0, "offset": np.radians(40)}),
             ("telemetry_drop", {}), ("push", {"body": "forearm", "force": [0, 0, -60]}),
             ("transport_delay", {"delay_s": 0.6}), ("packet_loss", {"drop_prob": 0.5})]
    out = []
    for name, kw in cases:
        s = ExoArmSystem()
        s.planner.goals.set_goals({})
        if name in ("transport_delay", "packet_loss"):
            s.transport = FaultInjectingTransport(s.transport, **kw, seed=1)
            s.executor.transport = s.transport
        s.run(0.05)
        s.sup.arm(); s.sup.activate()
        t_inj = s.clock()
        if name not in ("transport_delay", "packet_loss"):
            s.sim.inject(name, **kw)
        detected = None
        for k in range(300):
            if k % 50 == 0:
                s.manual([RC.MOVE_RIGHT, RC.MOVE_LEFT][k // 50 % 2])
            s.step()
            if detected is None and s.sup.state is not SafetyState.ACTIVE:
                detected = s.clock() - t_inj
        if name not in ("transport_delay", "packet_loss"):
            s.sim.inject("clear")
        s.run(1.0)
        tel = s.sim.telemetry()
        out.append({"fault": name, "detected_after_s": detected, "state": s.sup.state.value,
                    "reasons": list(s.sup.fault_reasons), "still_latched_after_clear": s.sup.state is not SafetyState.ACTIVE,
                    "actuator_cmd_timed_out": bool(tel.extra["cmd_timed_out"]),
                    "max_tracking_err_deg": float(max(s.metrics.tracking_err_deg or [0.0])),
                    "sim_rejected_commands": s.sim.rejected_commands})
    return out


def run(seconds: float = 180.0) -> Path:
    t0 = time.time()
    prof = synthetic_profile(pipeline="rc_tangent_space_lr")     # == tangent_space_lr unless adapted
    payload = {"origin": "synthetic",
               "note": "SYNTHETIC EEG + simulated arm. Decoding numbers here do not indicate real-EEG performance.",
               "calibration_cv": prof.meta.cv_metrics,
               "bci_session": bci_session(prof, seconds, session=0, run=1),
               "bci_session_cross_session": bci_session(prof, seconds, session=1, run=1),
               "bci_session_cross_session_adapted": bci_session(prof, seconds, session=1, run=1, adapt_s=60.0),
               "stop_response": stop_campaign(),
               "faults": fault_campaign()}
    payload["elapsed_s"] = time.time() - t0
    RESULTS_DIR.mkdir(exist_ok=True)
    p = RESULTS_DIR / "closed_loop_synthetic.json"
    p.write_text(json.dumps(payload, indent=1, default=float))
    return p
