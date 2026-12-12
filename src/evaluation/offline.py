"""Offline benchmarks on public EEG datasets (origin RECORDED only).

Protocols (no train/test leakage):
  PhysioNet EEGMMIDB
    cv5      within-session, 5-fold stratified, folds grouped by trial
    holdout  chronological: train runs R04+R08, test R12 (later in the session)
  BNCI 2014-001 (BCI IV 2a)
    cv5_T    within-session 5-fold on session T
    T->E     train session T, test session E (different day): real session transfer
    T->E rc  same, with unsupervised Riemannian re-centering of each session
             (uses unlabelled E covariances only; no E labels)
Reported: accuracy, balanced accuracy, macro-F1, confusion matrix, and for
rest-inclusive 3-class problems the rejection-aware metrics (rejection rate,
false-action rate, rest false-positive rate) at the configured thresholds.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression

from exoarm.calibration.dataset import EpochSet, epochs_from_recordings
from exoarm.calibration.drift import Recentering, session_shift
from exoarm.calibration.profile import channel_roles, cross_validate
from exoarm.decoder.ood import RiemannianOOD
from exoarm.decoder.pipelines import BASE_PIPELINES as PIPELINES, build_pipeline
from exoarm.evaluation.metrics import apply_rejection, classification_report, rejection_report

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _fit_eval(name, tr: EpochSet, te: EpochSet, conf=0.7, margin=0.15, ood_max=3.0, seed=0) -> dict:
    eeg, eog = channel_roles(tr)
    t0 = time.perf_counter()
    ref = tr.classes.index("rest") if "rest" in tr.classes else None
    pipe = build_pipeline(name, tr.fs, tr.pad, eeg, eog, (8.0, 30.0), len(tr.classes), seed,
                          reference_label=ref).fit(tr.X, tr.y)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    proba = pipe.predict_proba(te.X)
    infer_ms = 1000 * (time.perf_counter() - t0) / len(te)
    out = {"classification": classification_report(te.y, proba.argmax(1), te.classes),
           "fit_s": fit_s, "inference_ms_per_window": infer_ms}
    if "rest" in te.classes:
        z = RiemannianOOD(tr.fs, tr.pad, tuple(eeg), tuple(eog)).fit(tr.X, tr.y).zscore(te.X)
        out["with_rejection"] = rejection_report(te.y, apply_rejection(proba, conf, margin, z, ood_max),
                                                 list(te.classes), "rest")
    return out


def _recentered_eval(tr: EpochSet, te: EpochSet) -> dict:
    """Transductive re-centering upper bound: the test session's own (unlabelled) mean of ALL
    test windows is used. Not deployable online (needs the whole session); reported only as
    a reference point for `_adapted_eval`."""
    eeg, eog = channel_roles(tr)
    front = build_pipeline("mdm", tr.fs, tr.pad, eeg, eog)
    front.steps = front.steps[:-1]                      # eog, pick, bandpass, cov
    front.fit(tr.X, tr.y)
    Ctr, Cte = front.transform(tr.X), front.transform(te.X)
    Ztr = Recentering().fit(Ctr).transform(Ctr)
    Zte = Recentering().fit(Cte).transform(Cte)         # unlabelled target-session statistics only
    ts = TangentSpace(metric="riemann").fit(Ztr)
    clf = LogisticRegression(max_iter=2000).fit(ts.transform(Ztr), tr.y)
    pred = clf.predict(ts.transform(Zte))
    return {"classification": classification_report(te.y, pred, te.classes)}


def _adapted_eval(tr: EpochSet, adapt_rest: EpochSet, te: EpochSet, name: str = "rc_tangent_space_lr",
                  conf=0.7, margin=0.15, ood_max=3.0) -> dict:
    """Deployable session adaptation, as done online by OnlineDecoder.begin_adaptation:
    train on session T (reference = T rest windows), re-centre on rest windows recorded at the
    START of the new session (`adapt_rest`, disjoint runs from `te`), test on the later runs."""
    eeg, eog = channel_roles(tr)
    ref = tr.classes.index("rest")
    out = {"n_adapt_windows": len(adapt_rest), "n_test": len(te)}
    for adapted in (False, True):
        pipe = build_pipeline(name, tr.fs, tr.pad, eeg, eog, (8.0, 30.0), len(tr.classes),
                              reference_label=ref).fit(tr.X, tr.y)
        ood = RiemannianOOD(tr.fs, tr.pad, tuple(eeg), tuple(eog), recenter=True,
                            reference_label=ref).fit(tr.X, tr.y)
        if adapted:
            Z = adapt_rest.X
            for step in ("eog", "pick", "bandpass", "cov"):
                Z = pipe.named_steps[step].transform(Z)
            pipe.named_steps["recenter"].set_reference(Z)
            ood.set_reference(adapt_rest.X)
        proba = pipe.predict_proba(te.X)
        z = ood.zscore(te.X)
        out["adapted" if adapted else "not_adapted"] = {
            "classification": classification_report(te.y, proba.argmax(1), te.classes),
            "with_rejection": rejection_report(te.y, apply_rejection(proba, conf, margin, z, ood_max),
                                               list(te.classes), "rest")}
    return out


def _sub(es: EpochSet, classes) -> EpochSet:
    m = np.isin(es.y, [es.classes.index(c) for c in classes])
    s = es.subset(m)
    remap = {es.classes.index(c): i for i, c in enumerate(classes)}
    s.y = np.array([remap[v] for v in s.y])
    s.classes = tuple(classes)
    return s


# --------------------------------------------------------------- PhysioNet
def physionet_subject(subject: int, pipelines=PIPELINES) -> dict:
    from exoarm.evaluation.datasets import physionet_recordings
    recs = physionet_recordings(subject)
    kw = dict(window_s=2.0, tmin_s=0.5, pad_s=1.0)
    es3 = epochs_from_recordings(recs, ("rest", "left_hand", "right_hand"), **kw)
    tr3 = epochs_from_recordings(recs[:2], ("rest", "left_hand", "right_hand"), **kw)
    te3 = epochs_from_recordings(recs[2:], ("rest", "left_hand", "right_hand"), **kw)
    lr = ("left_hand", "right_hand")
    res = {"subject": subject, "origin": es3.origin.value, "n_epochs": es3.class_counts(), "pipelines": {}}
    for p in pipelines:
        res["pipelines"][p] = {
            "cv5_2class": cross_validate(_sub(es3, lr), p, n_splits=5),
            "cv5_3class": cross_validate(es3, p, n_splits=5, conf_thr=0.7, margin_thr=0.15, ood_max=3.0),
            "holdout_2class": _fit_eval(p, _sub(tr3, lr), _sub(te3, lr)),
            "holdout_3class": _fit_eval(p, tr3, te3),
        }
    return res


# -------------------------------------------------------------------- BNCI
def bnci_subject(subject: int, pipelines=PIPELINES) -> dict:
    from exoarm.evaluation.datasets import bnci2a_recordings
    kw = dict(window_s=2.0, tmin_s=0.5, pad_s=1.0)
    classes = ("rest", "left_hand", "right_hand", "feet", "tongue")
    T = epochs_from_recordings(bnci2a_recordings(subject, "T"), classes, **kw)
    E = epochs_from_recordings(bnci2a_recordings(subject, "E"), classes, **kw)
    lr, four, rlr = ("left_hand", "right_hand"), ("left_hand", "right_hand", "feet", "tongue"), \
        ("rest", "left_hand", "right_hand")
    res = {"subject": subject, "origin": T.origin.value, "n_epochs_T": T.class_counts(),
           "n_epochs_E": E.class_counts(), "session_shift": session_shift(T, E), "pipelines": {}}
    for p in pipelines:
        res["pipelines"][p] = {
            "cv5_T_2class": cross_validate(_sub(T, lr), p, n_splits=5),
            "TE_2class": _fit_eval(p, _sub(T, lr), _sub(E, lr)),
            "TE_4class": _fit_eval(p, _sub(T, four), _sub(E, four)),
            "TE_3class_rest": _fit_eval(p, _sub(T, rlr), _sub(E, rlr)),
        }
    res["recentered_ts_lr"] = {"TE_2class": _recentered_eval(_sub(T, lr), _sub(E, lr)),
                               "TE_4class": _recentered_eval(_sub(T, four), _sub(E, four))}
    # Deployable adaptation: rest windows of the first 2 E runs adapt; the last 4 E runs are tested.
    E_recs = bnci2a_recordings(subject, "E")
    E_head = epochs_from_recordings(E_recs[:2], classes, **kw)
    E_tail = epochs_from_recordings(E_recs[2:], classes, **kw)
    res["session_adaptation_3class"] = _adapted_eval(_sub(T, rlr), _sub(E_head, ("rest",)), _sub(E_tail, rlr))
    return res


# ---------------------------------------------------------------- summary
def _get(d, path):
    for k in path:
        d = d[k]
    return d


def _stats(vals) -> dict:
    """Mean/std/min/max over subjects, ignoring undefined values (e.g. accuracy on accepted
    windows when a subject had every window rejected); `nan_subjects` counts those."""
    v = np.array(vals, float)
    ok = v[np.isfinite(v)]
    if ok.size == 0:
        return {"mean": None, "std": None, "n": int(v.size), "nan_subjects": int(v.size)}
    return {"mean": float(ok.mean()), "std": float(ok.std()), "n": int(v.size), "nan_subjects": int(v.size - ok.size),
            "min": float(ok.min()), "max": float(ok.max())}


def summarize(results: list[dict], keys: list[tuple], pipelines) -> dict:
    out = {}
    for p in pipelines:
        out[p] = {}
        for k in keys:
            vals = []
            for r in results:
                try:
                    vals.append(_get(r["pipelines"][p], k))
                except KeyError:
                    pass
            if vals:
                out[p]["/".join(k)] = _stats(vals)
    return out


def run(dataset: str, subjects: list[int], pipelines=PIPELINES, n_jobs: int | None = None,
        out_dir: Path = RESULTS_DIR) -> Path:
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    fn = {"physionet": physionet_subject, "bnci2a": bnci_subject}[dataset]
    t0 = time.time()
    results = Parallel(n_jobs=n_jobs, verbose=0)(delayed(fn)(s, pipelines) for s in subjects)
    if dataset == "physionet":
        keys = [(c, *m) for c in ("cv5_2class", "cv5_3class", "holdout_2class", "holdout_3class")
                for m in (("classification", "accuracy"), ("classification", "balanced_accuracy"),
                          ("classification", "f1_macro"))]
        keys += [(c, "with_rejection", m) for c in ("cv5_3class", "holdout_3class")
                 for m in ("rejection_rate", "accuracy_accepted", "false_action_rate", "rest_false_positive_rate")]
        keys += [("holdout_3class", "inference_ms_per_window")]
    else:
        keys = [(c, "classification", m) for c in ("cv5_T_2class", "TE_2class", "TE_4class", "TE_3class_rest")
                for m in ("accuracy", "balanced_accuracy", "f1_macro")]
        keys += [("TE_3class_rest", "with_rejection", m)
                 for m in ("rejection_rate", "accuracy_accepted", "false_action_rate", "rest_false_positive_rate")]
        keys += [("TE_4class", "inference_ms_per_window")]
    summary = summarize(results, keys, pipelines)
    if dataset == "bnci2a":
        for task in ("TE_2class", "TE_4class"):
            v = [r["recentered_ts_lr"][task]["classification"]["balanced_accuracy"] for r in results]
            summary.setdefault("recentered_ts_lr", {})[f"{task}/classification/balanced_accuracy"] = _stats(v)
        for variant in ("not_adapted", "adapted"):
            for path_ in (("classification", "balanced_accuracy"), ("with_rejection", "rejection_rate"),
                          ("with_rejection", "accuracy_accepted"), ("with_rejection", "rest_false_positive_rate"),
                          ("with_rejection", "false_action_rate")):
                v = [_get(r["session_adaptation_3class"][variant], path_) for r in results]
                summary.setdefault("session_adaptation_3class", {})[f"{variant}/{'/'.join(path_)}"] = _stats(v)
        summary["session_shift_ratio"] = {"mean": float(np.mean([r["session_shift"]["shift_ratio"] for r in results]))}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"offline_{dataset}.json"
    payload = {"dataset": dataset, "origin": "recorded", "subjects": subjects, "pipelines": list(pipelines),
               "elapsed_s": time.time() - t0, "summary": summary, "per_subject": results}
    path.write_text(json.dumps(payload, indent=1, default=float))
    return path
