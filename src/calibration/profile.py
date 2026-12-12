"""Per-user decoder profile: training, leak-free validation, save/restore.

Profiles are pickles (scikit-learn objects). Pickle executes code on load, so
`load_profile` verifies a SHA-256 digest recorded at save time and refuses files
whose digest or library versions do not match. Only load profiles you created.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyriemann
import sklearn

from exoarm.calibration.dataset import EpochSet, grouped_folds
from exoarm.core.config import MODELS_DIR
from exoarm.core.types import ChannelType, SignalOrigin
from exoarm.decoder.ood import RiemannianOOD
from exoarm.decoder.pipelines import build_pipeline
from exoarm.evaluation.metrics import apply_rejection, classification_report, rejection_report

PROFILE_FORMAT = 1


@dataclass
class ProfileMeta:
    user: str
    pipeline: str
    classes: list[str]
    fs: float
    ch_names: list[str]
    ch_types: list[str]
    eeg_idx: list[int]
    eog_idx: list[int]
    window_s: float
    pad_s: float
    band: list[float]
    origin: str
    sessions: list[str]
    created: str
    n_epochs: int
    class_counts: dict
    cv_metrics: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    format: int = PROFILE_FORMAT


@dataclass
class UserProfile:
    meta: ProfileMeta
    pipeline: object
    ood: RiemannianOOD

    @property
    def origin(self) -> SignalOrigin:
        return SignalOrigin(self.meta.origin)

    def check_compatible(self, fs: float, ch_names) -> None:
        if abs(fs - self.meta.fs) > 1e-6:
            raise ValueError(f"profile trained at {self.meta.fs} Hz, stream is {fs} Hz")
        if list(ch_names) != self.meta.ch_names:
            raise ValueError("stream channel layout differs from the calibration layout")


def _versions() -> dict:
    return {"sklearn": sklearn.__version__, "pyriemann": pyriemann.__version__, "numpy": np.__version__}


def channel_roles(es: EpochSet) -> tuple[list[int], list[int]]:
    eeg = [i for i, t in enumerate(es.ch_types) if t is ChannelType.EEG]
    eog = [i for i, t in enumerate(es.ch_types) if t is ChannelType.EOG]
    return eeg, eog


def cross_validate(es: EpochSet, pipeline: str, n_splits: int = 5, conf_thr: float = 0.7,
                   margin_thr: float = 0.0, ood_max: float = np.inf, band=(8.0, 30.0), seed: int = 0) -> dict:
    """Trial-grouped stratified CV. Returns pooled metrics over all folds."""
    eeg, eog = channel_roles(es)
    yt, yp, yr = [], [], []
    for tr, te in grouped_folds(es, n_splits=n_splits, seed=seed):
        pipe = build_pipeline(pipeline, es.fs, es.pad, eeg, eog, band, len(es.classes), seed).fit(tr.X, tr.y)
        proba = pipe.predict_proba(te.X)
        z = RiemannianOOD(es.fs, es.pad, tuple(eeg), tuple(eog), tuple(band)).fit(tr.X, tr.y).zscore(te.X) \
            if np.isfinite(ood_max) else None
        yt.append(te.y)
        yp.append(proba.argmax(1))
        yr.append(apply_rejection(proba, conf_thr, margin_thr, z, ood_max))
    yt, yp, yr = map(np.concatenate, (yt, yp, yr))
    rest = "rest" if "rest" in es.classes else None
    return {"classification": classification_report(yt, yp, es.classes),
            "with_rejection": rejection_report(yt, yr, list(es.classes), rest),
            "origin": es.origin.value, "n_splits": n_splits}


def train_profile(es: EpochSet, user: str, pipeline: str = "tangent_space_lr", band=(8.0, 30.0),
                  validate: bool = True, conf_thr: float = 0.7, seed: int = 0) -> UserProfile:
    eeg, eog = channel_roles(es)
    if not eeg:
        raise ValueError("no EEG channels in epoch set")
    cv = cross_validate(es, pipeline, conf_thr=conf_thr, band=band, seed=seed) if validate else {}
    pipe = build_pipeline(pipeline, es.fs, es.pad, eeg, eog, band, len(es.classes), seed).fit(es.X, es.y)
    ood = RiemannianOOD(es.fs, es.pad, tuple(eeg), tuple(eog), tuple(band)).fit(es.X, es.y)
    meta = ProfileMeta(
        user=user, pipeline=pipeline, classes=list(es.classes), fs=es.fs, ch_names=list(es.ch_names),
        ch_types=[t.value for t in es.ch_types], eeg_idx=eeg, eog_idx=eog,
        window_s=es.window_samples / es.fs, pad_s=es.pad / es.fs, band=list(band), origin=es.origin.value,
        sessions=sorted(set(es.session.tolist())), created=dt.datetime.now().isoformat(timespec="seconds"),
        n_epochs=len(es), class_counts=es.class_counts(), cv_metrics=cv, versions=_versions())
    return UserProfile(meta, pipe, ood)


def save_profile(p: UserProfile, root: Path | str = MODELS_DIR) -> Path:
    stamp = p.meta.created.replace(":", "").replace("-", "")
    d = Path(root) / p.meta.user / stamp
    d.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps({"pipeline": p.pipeline, "ood": p.ood}, protocol=5)
    (d / "model.pkl").write_bytes(blob)
    meta = asdict(p.meta)
    meta["sha256"] = hashlib.sha256(blob).hexdigest()
    (d / "profile.json").write_text(json.dumps(meta, indent=2, default=float))
    latest = Path(root) / p.meta.user / "LATEST"
    latest.write_text(stamp)
    return d


def load_profile(path: Path | str, strict_versions: bool = True) -> UserProfile:
    d = Path(path)
    if (d / "LATEST").exists():
        d = d / (d / "LATEST").read_text().strip()
    meta = json.loads((d / "profile.json").read_text())
    blob = (d / "model.pkl").read_bytes()
    digest = meta.pop("sha256", None)
    if digest != hashlib.sha256(blob).hexdigest():
        raise ValueError(f"profile {d} failed integrity check (sha256 mismatch); refusing to unpickle")
    if meta.get("format") != PROFILE_FORMAT:
        raise ValueError("unsupported profile format")
    if strict_versions and meta.get("versions") != _versions():
        raise ValueError(f"profile built with {meta.get('versions')}, running {_versions()}; recalibrate")
    objs = pickle.loads(blob)
    return UserProfile(ProfileMeta(**meta), objs["pipeline"], objs["ood"])
