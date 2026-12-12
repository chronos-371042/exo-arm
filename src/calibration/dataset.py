"""Calibration recordings, epoching and leak-free train/test splitting.

Epochs keep `pad` samples *before* the analysis window. Pipelines band-pass the
padded epoch causally and then drop the pad, which reproduces exactly what the
online decoder does with its ring buffer (no future samples, no filter start-up
transient inside the window).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import zlib

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from exoarm.core.types import ChannelType, SignalOrigin
from exoarm.filter.design import causal_filter, mi_filter_bank
from exoarm.signal.base import StreamInfo


@dataclass
class Event:
    onset: int          # sample index
    duration: int       # samples
    label: str          # intent name, e.g. "left_hand", "rest"
    trial_id: int


@dataclass
class Recording:
    data: np.ndarray            # (n_ch, n) µV, unfiltered
    info: StreamInfo
    events: list[Event]
    subject: str
    session: str
    run: str = "0"


@dataclass
class EpochSet:
    X: np.ndarray               # (n_epochs, n_ch, pad + n_win) broad-filtered µV
    y: np.ndarray               # int labels -> classes[y]
    classes: tuple[str, ...]
    trial_id: np.ndarray        # globally unique per trial (windows of one trial share it)
    session: np.ndarray         # session label per epoch
    subject: str
    fs: float
    ch_names: tuple[str, ...]
    ch_types: tuple[ChannelType, ...]
    origin: SignalOrigin
    pad: int
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask) -> "EpochSet":
        m = np.asarray(mask)
        return EpochSet(self.X[m], self.y[m], self.classes, self.trial_id[m], self.session[m], self.subject,
                        self.fs, self.ch_names, self.ch_types, self.origin, self.pad, dict(self.meta))

    @property
    def window_samples(self) -> int:
        return self.X.shape[-1] - self.pad

    def info(self) -> StreamInfo:
        return StreamInfo(fs=self.fs, ch_names=self.ch_names, ch_types=self.ch_types, origin=self.origin,
                          device=self.meta.get("device", "epochs"))

    def class_counts(self) -> dict[str, int]:
        return {c: int((self.y == i).sum()) for i, c in enumerate(self.classes)}


def epochs_from_recordings(recs: list[Recording], classes: tuple[str, ...], window_s: float = 2.0,
                           tmin_s: float = 0.5, step_s: float | None = None, pad_s: float = 1.0,
                           filter_cfg: dict | None = None) -> EpochSet:
    """Cut windows [onset+tmin, onset+tmin+window] (+pad before) from every event.

    With step_s, several overlapping windows are cut per event; they share the
    event's trial_id so splitting by trial keeps them on one side.
    """
    if not recs:
        raise ValueError("no recordings")
    info0 = recs[0].info
    origins = {r.info.origin for r in recs}
    if len(origins) != 1:
        raise ValueError(f"refusing to mix signal origins in one epoch set: {origins}")
    fs = info0.fs
    win, pad, t0 = int(round(window_s * fs)), int(round(pad_s * fs)), int(round(tmin_s * fs))
    Xs, ys, tids, sess = [], [], [], []
    seen: dict[str, int] = {}
    for r in recs:
        if r.info.ch_names != info0.ch_names or r.info.fs != fs:
            raise ValueError("recordings have different channel layouts or sampling rates")
        broad, _ = mi_filter_bank(fs, filter_cfg or {})
        xf = causal_filter(np.nan_to_num(r.data), broad)
        for ev in r.events:
            if ev.label not in classes:
                continue
            seen[ev.label] = seen.get(ev.label, 0) + 1
            starts = [ev.onset + t0]
            if step_s:
                st = int(round(step_s * fs))
                starts = list(range(ev.onset + t0, ev.onset + ev.duration - win + 1, st)) or starts
            for s in starts:
                a, b = s - pad, s + win
                if a < 0 or b > xf.shape[1] or b > ev.onset + ev.duration + 1:
                    continue
                Xs.append(xf[:, a:b])
                ys.append(classes.index(ev.label))
                tids.append(zlib.crc32(f"{r.subject}|{r.session}|{r.run}|{ev.trial_id}".encode()))  # deterministic
                sess.append(r.session)
    if not Xs:
        raise ValueError("no epochs could be extracted")
    got = set(ys)
    lost = [c for c in seen if classes.index(c) not in got]
    if lost:
        # events of these classes exist but none is long enough for tmin + window: silently
        # dropping a class would turn e.g. a 3-class rest/left/right task into a 2-class one.
        raise ValueError(f"classes {lost} have events but no event fits tmin={tmin_s}s + window={window_s}s")
    return EpochSet(np.stack(Xs), np.array(ys), tuple(classes), np.array(tids), np.array(sess), recs[0].subject,
                    fs, info0.ch_names, info0.ch_types, info0.origin, pad,
                    {"window_s": window_s, "tmin_s": tmin_s, "device": info0.device})


# --- leak-free splitting ---------------------------------------------------------

def assert_no_leak(train: EpochSet, test: EpochSet, across_sessions: bool = False) -> None:
    shared = set(train.trial_id.tolist()) & set(test.trial_id.tolist())
    if shared:
        raise AssertionError(f"{len(shared)} trial(s) appear in both train and test")
    if across_sessions:
        s = set(train.session.tolist()) & set(test.session.tolist())
        if s:
            raise AssertionError(f"session(s) {s} appear in both train and test")


def split_by_session(es: EpochSet, train_sessions, test_sessions) -> tuple[EpochSet, EpochSet]:
    tr = es.subset(np.isin(es.session, list(train_sessions)))
    te = es.subset(np.isin(es.session, list(test_sessions)))
    assert_no_leak(tr, te, across_sessions=True)
    return tr, te


def grouped_folds(es: EpochSet, n_splits: int = 5, seed: int = 0):
    """Stratified K-fold where all windows of one trial stay in the same fold."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in cv.split(es.X, es.y, groups=es.trial_id):
        a, b = es.subset(tr), es.subset(te)
        assert_no_leak(a, b)
        yield a, b
