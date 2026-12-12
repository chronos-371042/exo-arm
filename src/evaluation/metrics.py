"""Classification and closed-loop metrics, including rejection-aware ones.

Conventions: y_pred == REJECT (-1) means the decoder abstained (no command).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

REJECT = -1


def classification_report(y_true, y_pred, classes) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(classes)))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classes": list(classes),
        "chance_level": float(1.0 / len(classes)),
    }


def rejection_report(y_true, y_pred_with_reject, classes, rest_label: str | None = "rest") -> dict:
    """Metrics for a decoder that may abstain.

    * rejection_rate         fraction of windows with no decision
    * accuracy_accepted      accuracy over windows that produced a decision
    * false_action_rate      windows that produced a *wrong motion* intent / all windows
                             ("誤動作発生率": accepted, non-rest prediction != truth)
    * rest_false_positive    rest windows decoded as a motion class and accepted
    """
    y, p = np.asarray(y_true), np.asarray(y_pred_with_reject)
    acc_mask = p != REJECT
    rest = classes.index(rest_label) if rest_label in classes else None
    motion_pred = acc_mask & ((p != rest) if rest is not None else True)
    out = {
        "n": int(len(y)),
        "rejection_rate": float(1 - acc_mask.mean()) if len(y) else 0.0,
        "accuracy_accepted": float((p[acc_mask] == y[acc_mask]).mean()) if acc_mask.any() else float("nan"),
        "false_action_rate": float((motion_pred & (p != y)).mean()) if len(y) else 0.0,
    }
    if rest is not None:
        rm = y == rest
        out["rest_false_positive_rate"] = float((motion_pred[rm]).mean()) if rm.any() else float("nan")
        out["rest_windows"] = int(rm.sum())
    return out


def apply_rejection(proba: np.ndarray, conf_thr: float, margin_thr: float = 0.0,
                    ood_z: np.ndarray | None = None, ood_max: float = np.inf) -> np.ndarray:
    srt = np.sort(proba, axis=1)
    top, second = srt[:, -1], srt[:, -2] if proba.shape[1] > 1 else np.zeros(len(proba))
    pred = proba.argmax(1)
    reject = (top < conf_thr) | ((top - second) < margin_thr)
    if ood_z is not None:
        reject |= ood_z > ood_max
    return np.where(reject, REJECT, pred)


def itr_bits_per_min(accuracy: float, n_classes: int, trial_s: float) -> float:
    """Wolpaw information transfer rate."""
    p, n = float(np.clip(accuracy, 1e-9, 1 - 1e-9)), n_classes
    if p <= 1.0 / n:
        return 0.0
    bits = np.log2(n) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n - 1))
    return float(bits * 60.0 / trial_s)
