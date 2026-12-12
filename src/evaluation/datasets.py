"""Loaders for public motor-imagery EEG datasets -> calibration.Recording (origin RECORDED).

PhysioNet EEG Motor Movement/Imagery (EEGMMIDB, Schalk et al. 2004; Goldberger et al. 2000)
  109 subjects, 64 EEG @160 Hz, one session. Imagery runs 4, 8, 12: T0 rest, T1 left fist,
  T2 right fist (~4 s each). Downloaded through mne.datasets.eegbci.

BNCI 2014-001 = BCI Competition IV 2a (Tangermann et al. 2012)
  9 subjects, 2 sessions on different days (T, E), 22 EEG + 3 EOG @250 Hz, 4 classes
  (left hand, right hand, feet, tongue), 72 trials/class/session. Trial: fixation at t=0,
  cue at t=2 s, imagery until t=6 s. Downloaded from the BNCI Horizon 2020 server.
"""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import numpy as np

from exoarm.calibration.dataset import Event, Recording
from exoarm.core.config import DATASETS_DIR
from exoarm.core.types import ChannelType, SignalOrigin
from exoarm.signal.base import StreamInfo

PHYSIONET_MOTOR = ("FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
                   "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6")
PHYSIONET_FRONTAL = ("Fp1", "Fp2")
PHYSIONET_BAD_SUBJECTS = (88, 92, 100, 104)   # sampling-rate / annotation irregularities reported in literature
BNCI_URL = "https://bnci-horizon-2020.eu/database/data-sets/001-2014/A{subject:02d}{session}.mat"
BNCI_EEG = ("Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "CP3", "CP1",
            "CPz", "CP2", "CP4", "P1", "Pz", "P2", "POz")
BNCI_EOG = ("EOG-left", "EOG-central", "EOG-right")
BNCI_CLASSES = {1: "left_hand", 2: "right_hand", 3: "feet", 4: "tongue"}


# ------------------------------------------------------------------ PhysioNet
def physionet_recordings(subject: int, runs=(4, 8, 12), root: Path = DATASETS_DIR / "physionet",
                         channels=PHYSIONET_FRONTAL + PHYSIONET_MOTOR) -> list[Recording]:
    import mne
    from mne.datasets import eegbci
    root.mkdir(parents=True, exist_ok=True)
    paths = eegbci.load_data(subject, list(runs), path=str(root), update_path=False, verbose="ERROR")
    recs = []
    for run, p in zip(runs, paths):
        raw = mne.io.read_raw_edf(p, preload=True, verbose="ERROR")
        eegbci.standardize(raw)
        raw.pick(list(channels))
        fs = float(raw.info["sfreq"])
        data = raw.get_data() * 1e6
        # no EOG electrodes in EEGMMIDB: Fp1/Fp2 serve as ocular reference channels (typed EOG),
        # which removes them from the decoder set and feeds the EOG regression
        types = tuple(ChannelType.EOG if n in PHYSIONET_FRONTAL else ChannelType.EEG for n in raw.ch_names)
        info = StreamInfo(fs, tuple(raw.ch_names), types, SignalOrigin.RECORDED,
                          f"physionet-eegmmidb:S{subject:03d}R{run:02d}")
        events = []
        for k, a in enumerate(raw.annotations):
            label = {"T0": "rest", "T1": "left_hand", "T2": "right_hand"}.get(a["description"])
            if label is None:
                continue
            events.append(Event(int(round(a["onset"] * fs)), int(round(a["duration"] * fs)), label, k))
        recs.append(Recording(data, info, events, subject=f"S{subject:03d}", session="s1", run=f"R{run:02d}"))
    return recs


# ------------------------------------------------------------------- BNCI 2a
def fetch_bnci2a(subject: int, session: str, root: Path = DATASETS_DIR / "bnci2014_001") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p = root / f"A{subject:02d}{session}.mat"
    if not p.exists() or p.stat().st_size < 1_000_000:
        tmp = p.with_suffix(".part")
        req = urllib.request.Request(BNCI_URL.format(subject=subject, session=session),
                                     headers={"User-Agent": "exoarm-dataset-fetch"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(p)
    return p


def bnci2a_recordings(subject: int, session: str, root: Path = DATASETS_DIR / "bnci2014_001",
                      rest_from_fixation: bool = True) -> list[Recording]:
    """One Recording per MI run. Adds a 'rest' event for the 2 s fixation period before
    each cue (no imagery instructed yet) when rest_from_fixation is True."""
    from scipy.io import loadmat
    p = fetch_bnci2a(subject, session, root)
    m = loadmat(p, squeeze_me=True, struct_as_record=False)["data"]
    recs = []
    for r_i, run in enumerate(np.atleast_1d(m)):
        trials = np.atleast_1d(run.trial)
        if trials.size == 0:
            continue                    # EOG calibration runs
        fs = float(run.fs)
        X = np.asarray(run.X, float).T  # (25, n) µV
        names = BNCI_EEG + BNCI_EOG
        types = tuple([ChannelType.EEG] * 22 + [ChannelType.EOG] * 3)
        info = StreamInfo(fs, names, types, SignalOrigin.RECORDED, f"bnci2014-001:A{subject:02d}{session}")
        artifacts = np.atleast_1d(run.artifacts) if hasattr(run, "artifacts") else np.zeros(trials.size)
        ys = np.atleast_1d(run.y)
        events = []
        for k, (onset, y) in enumerate(zip(trials, ys)):
            onset = int(onset) - 1     # MATLAB 1-based
            cue = onset + int(2 * fs)
            tid = r_i * 1000 + k
            events.append(Event(cue, int(4 * fs), BNCI_CLASSES[int(y)], tid))
            if rest_from_fixation:
                # Fixation period [trial onset, cue) is the rest window. The event starts 0.5 s
                # earlier so that the standard epoch tmin=0.5 s puts the 2 s window exactly on
                # [onset, onset+2 s] and never overlaps the cue.
                pre = int(0.5 * fs)
                events.append(Event(onset - pre, int(2 * fs) + pre, "rest", 500_000 + tid))
        rec = Recording(X, info, events, subject=f"A{subject:02d}", session=session, run=str(r_i))
        rec.artifact_trials = artifacts  # expert-marked artefact trials (kept, reported)
        recs.append(rec)
    return recs
