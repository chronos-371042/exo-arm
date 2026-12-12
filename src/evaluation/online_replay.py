"""Pseudo-online evaluation on RECORDED EEG.

A profile is calibrated on earlier runs; a later run is replayed sample-by-sample
through the same OnlineDecoder used in closed loop (causal filters, quality gate,
rejection) and through the SafetySupervisor's intent gate (confidence, quality,
persistence). We count what would have reached the arm:

  * confirmed_correct / confirmed_wrong      confirmed motion intents in task periods
  * false_actions_in_rest_per_min            confirmed motion intents while the person rested
  * rejection rate, accuracy of accepted single decisions, per-window latency
Ground truth for a decision = the annotation covering >= 75 % of its 2-s window.
"""
from __future__ import annotations

import time

import numpy as np

from exoarm.calibration.dataset import epochs_from_recordings
from exoarm.calibration.profile import train_profile
from exoarm.core.clock import VirtualClock
from exoarm.core.config import load_config
from exoarm.core.types import Intent, JointState
from exoarm.decoder.online import DecoderConfig, OnlineDecoder
from exoarm.kinematics.arm import ArmKinematics, ArmSpec
from exoarm.safety.supervisor import SafetyConfig, SafetySupervisor
from exoarm.signal.file_source import ArraySource

RESULTS_DIR = __import__("pathlib").Path(__file__).resolve().parents[2] / "results"


def _truth_at(events, fs, t_end, win_s, n_total):
    a, b = int((t_end - win_s) * fs), int(t_end * fs)
    lab = np.full(n_total, "", dtype=object)
    for e in events:
        lab[e.onset:e.onset + e.duration] = e.label
    seg = lab[max(0, a):b]
    if len(seg) == 0:
        return None
    vals, counts = np.unique(seg, return_counts=True)
    k = counts.argmax()
    return vals[k] if counts[k] >= 0.75 * len(seg) and vals[k] != "" else None


def replay(train_recs, test_rec, classes=("rest", "left_hand", "right_hand"), pipeline="tangent_space_lr",
           dec_cfg: DecoderConfig | None = None, persistence: int = 3, keep_rows: bool = False) -> dict:
    es = epochs_from_recordings(train_recs, classes, window_s=2.0, tmin_s=0.5, pad_s=1.0)
    prof = train_profile(es, es.subject, pipeline, validate=False)
    clk = VirtualClock()
    src = ArraySource(test_rec.data, test_rec.info, realtime=True, clock=clk)
    src.start()
    dec = OnlineDecoder(prof, src, dec_cfg or DecoderConfig())
    cfg = load_config()
    kin = ArmKinematics(ArmSpec.from_config(cfg))
    sup = SafetySupervisor(kin, SafetyConfig.from_dict(cfg.get("safety")), clk)
    sup.cfg.persistence_required = persistence
    rows, wall = [], []
    fs = test_rec.info.fs
    n = test_rec.data.shape[1]
    while src.health.state.value != "ended":
        clk.advance(0.05)
        sup.observe_telemetry(JointState(kin.spec.home, np.zeros(3), 1.0, clk()))
        if sup.state.value == "DISARMED":
            sup.arm(); sup.activate()
        t0 = time.perf_counter()
        ests = dec.poll()
        if ests:
            wall.append((time.perf_counter() - t0) / len(ests))
        for e in ests:
            conf = sup.gate_intent(e)
            truth = None if not np.isfinite(e.window_end_time) else _truth_at(
                test_rec.events, fs, e.window_end_time - src._t0 + 1 / fs, prof.meta.window_s, n)
            rows.append((e, conf, truth))
    decided = [(e, t) for e, c, t in rows if t is not None and not e.rejected]
    labelled = [(e, t) for e, c, t in rows if t is not None]
    conf_rows = [(c, t) for e, c, t in rows if c is not None and c is not Intent.REST]
    rest_time_min = sum(ev.duration for ev in test_rec.events if ev.label == "rest") / fs / 60
    out = {
        "origin": test_rec.info.origin.value, "device": test_rec.info.device, "pipeline": pipeline,
        "decisions": len(rows), "labelled_decisions": len(labelled),
        "rejection_rate": float(np.mean([e.rejected for e, _ in labelled])) if labelled else float("nan"),
        "accuracy_accepted": float(np.mean([e.intent.value == t for e, t in decided])) if decided else float("nan"),
        "confirmed_motion_intents": len(conf_rows),
        "confirmed_correct": sum(1 for c, t in conf_rows if c.value == t),
        "confirmed_wrong_class": sum(1 for c, t in conf_rows if t not in (None, "rest") and c.value != t),
        "confirmed_during_rest": sum(1 for c, t in conf_rows if t == "rest"),
        "false_actions_in_rest_per_min": sum(1 for c, t in conf_rows if t == "rest") / max(rest_time_min, 1e-9),
        "decoder_latency_ms_mean": 1000 * float(np.mean(wall)) if wall else float("nan"),
        "decoder_latency_ms_p95": 1000 * float(np.percentile(wall, 95)) if wall else float("nan"),
        "reject_reasons": _reasons([e for e, _, _ in rows]),
    }
    if keep_rows:
        out["_rows"] = [(e, t) for e, _, t in rows]
    return out


def gate_sweep(rows, test_rec, fs, win_s, thresholds=(0.6, 0.7, 0.8, 0.9), persistences=(1, 2, 3, 4, 6)):
    """Operating points: re-run the SafetySupervisor intent gate over recorded estimates with
    different confidence thresholds / persistence counts. `rows` from a permissive decoder run."""
    from dataclasses import replace
    cfg = load_config()
    kin = ArmKinematics(ArmSpec.from_config(cfg))
    rest_min = sum(ev.duration for ev in test_rec.events if ev.label == "rest") / fs / 60
    task_min = sum(ev.duration for ev in test_rec.events if ev.label != "rest") / fs / 60
    out = []
    for thr in thresholds:
        for n_req in persistences:
            clk = VirtualClock()
            sup = SafetySupervisor(kin, SafetyConfig(confidence_threshold=thr, persistence_required=n_req,
                                                     persistence_window_s=0.25 * n_req + 0.1), clk)
            sup.observe_telemetry(JointState(kin.spec.home, np.zeros(3), 1.0, 0.0))
            sup.arm(); sup.activate()
            correct = wrong = rest = 0
            for e, truth in rows:
                clk.t = e.timestamp
                sup.heartbeat("telemetry")
                c = sup.gate_intent(e)
                if c is None or c is Intent.REST:
                    continue
                if truth == "rest":
                    rest += 1
                elif truth is not None and truth == c.value:
                    correct += 1
                elif truth is not None:
                    wrong += 1
            out.append({"confidence_threshold": thr, "persistence": n_req,
                        "correct_per_task_min": correct / max(task_min, 1e-9),
                        "wrong_class_per_task_min": wrong / max(task_min, 1e-9),
                        "false_actions_in_rest_per_min": rest / max(rest_min, 1e-9)})
    return out


def _reasons(ests):
    out = {}
    for e in ests:
        if e.rejected:
            k = (e.reject_reason or "").split(" ")[0].split(":")[0]
            out[k] = out.get(k, 0) + 1
    return out


def physionet_replay(subject: int, pipeline: str = "tangent_space_lr", sweep: bool = True) -> dict:
    from exoarm.evaluation.datasets import physionet_recordings
    recs = physionet_recordings(subject)
    r = replay(recs[:2], recs[2], pipeline=pipeline)
    if sweep:
        # permissive decoder (no confidence/margin rejection; quality + OOD still active),
        # then sweep the supervisor gate offline
        rp = replay(recs[:2], recs[2], pipeline=pipeline,
                    dec_cfg=DecoderConfig(confidence_threshold=0.0, margin_threshold=0.0), keep_rows=True)
        r["gate_sweep"] = gate_sweep(rp.pop("_rows"), recs[2], recs[2].info.fs, 2.0)
    r["subject"] = subject
    return r


def run(subjects, pipeline: str = "tangent_space_lr", n_jobs: int | None = None):
    import json
    import os
    from joblib import Parallel, delayed
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    res = Parallel(n_jobs=n_jobs)(delayed(physionet_replay)(s, pipeline) for s in subjects)
    keys = ("rejection_rate", "accuracy_accepted", "false_actions_in_rest_per_min", "confirmed_motion_intents",
            "confirmed_correct", "confirmed_wrong_class", "confirmed_during_rest", "decoder_latency_ms_mean",
            "decoder_latency_ms_p95")
    summ = {k: {"mean": float(np.nanmean([r[k] for r in res])), "median": float(np.nanmedian([r[k] for r in res])),
                "max": float(np.nanmax([r[k] for r in res]))} for k in keys}
    sweep = {}
    for r in res:
        for row in r.get("gate_sweep", []):
            key = f"thr={row['confidence_threshold']},N={row['persistence']}"
            sweep.setdefault(key, []).append(row)
    summ["gate_sweep_mean"] = {k: {m: float(np.mean([x[m] for x in v])) for m in
                                   ("correct_per_task_min", "wrong_class_per_task_min", "false_actions_in_rest_per_min")}
                               | {"subjects_with_any_rest_false_action": int(sum(x["false_actions_in_rest_per_min"] > 0 for x in v))}
                               for k, v in sweep.items()}
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "online_replay_physionet.json"
    path.write_text(json.dumps({"dataset": "physionet", "origin": "recorded", "pipeline": pipeline,
                                "subjects": list(subjects), "summary": summ, "per_subject": res},
                               indent=1, default=float))
    return path
