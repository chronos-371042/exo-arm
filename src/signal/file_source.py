"""Replay of recorded signals (EDF via MNE, CSV) and CSV recording.

Origin rules (strict):
* EDF/BDF files are assumed RECORDED (from a person) unless `origin=` says otherwise.
* CSV files must declare `# origin=real|recorded|synthetic` in the header, or the
  caller must pass `origin=` explicitly. Recordings of synthetic streams stay SYNTHETIC.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from exoarm.core.types import ChannelType, SignalOrigin, now
from exoarm.signal.base import SignalChunk, SignalSource, StreamInfo

_TYPE_MAP = {"eeg": ChannelType.EEG, "emg": ChannelType.EMG, "eog": ChannelType.EOG}


def load_edf(path: str | Path, origin: SignalOrigin = SignalOrigin.RECORDED):
    import mne
    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    types = raw.get_channel_types()
    ch_types = tuple(_TYPE_MAP.get(t, ChannelType.MISC) for t in types)
    data = raw.get_data() * 1e6  # V -> µV
    info = StreamInfo(fs=float(raw.info["sfreq"]), ch_names=tuple(n.strip(".") for n in raw.ch_names),
                      ch_types=ch_types, origin=origin, device=f"edf:{Path(path).name}")
    annotations = [(float(a["onset"]), float(a["duration"]), str(a["description"])) for a in raw.annotations]
    return data, info, annotations


def write_csv(path: str | Path, data: np.ndarray, timestamps: np.ndarray, info: StreamInfo,
              labels: np.ndarray | None = None) -> None:
    path = Path(path)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# origin={info.origin.value}\n# fs={info.fs}\n# device={info.device}\n")
        f.write("# types=" + ",".join(t.value for t in info.ch_types) + "\n")
        cols = ["timestamp", *info.ch_names] + (["label"] if labels is not None else [])
        f.write(",".join(cols) + "\n")
        mat = np.vstack([timestamps[None, :], data] + ([labels[None, :]] if labels is not None else []))
        np.savetxt(f, mat.T, delimiter=",", fmt="%.6f")


def load_csv(path: str | Path, origin: SignalOrigin | None = None, fs: float | None = None):
    meta: dict[str, str] = {}
    header = None
    rows: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if header is None and line.startswith("#"):
                k, _, v = line[1:].strip().partition("=")
                meta[k.strip()] = v.strip()
            elif header is None:
                header = [h.strip() for h in line.strip().split(",")]
            elif line.strip():
                rows.append(line)
    if header is None:
        raise ValueError("CSV has no column header")
    arr = np.loadtxt(rows, delimiter=",", ndmin=2)
    declared = meta.get("origin")
    if origin is None:
        if declared is None:
            raise ValueError("CSV does not declare '# origin=' and no origin was given: refusing to guess "
                             "whether the data are real, recorded or synthetic")
        origin = SignalOrigin(declared)
    elif declared is not None and SignalOrigin(declared) is not origin:
        raise ValueError(f"origin mismatch: file says {declared}, caller says {origin.value}")
    fs = float(meta.get("fs", fs or 0)) or None
    if fs is None:
        raise ValueError("sampling frequency unknown (add '# fs=' header or pass fs=)")
    cols = header
    ts_i = cols.index("timestamp") if "timestamp" in cols else None
    lab_i = cols.index("label") if "label" in cols else None
    ch_idx = [i for i in range(len(cols)) if i not in (ts_i, lab_i)]
    names = tuple(cols[i] for i in ch_idx)
    if "types" in meta:
        types = tuple(ChannelType(t) for t in meta["types"].split(","))
    else:
        types = tuple(ChannelType.EEG for _ in names)
    data = arr[:, ch_idx].T
    ts = arr[:, ts_i] if ts_i is not None else np.arange(arr.shape[0]) / fs
    labels = arr[:, lab_i].astype(int) if lab_i is not None else None
    info = StreamInfo(fs=fs, ch_names=names, ch_types=types, origin=origin,
                      device=meta.get("device", f"csv:{Path(path).name}"))
    return data, ts, info, labels


class ArraySource(SignalSource):
    """Replays an in-memory recording, paced by `clock` (or instantly if realtime=False)."""

    def __init__(self, data: np.ndarray, info: StreamInfo, timestamps: np.ndarray | None = None,
                 labels: np.ndarray | None = None, realtime: bool = True, chunk: int = 32,
                 clock: Callable[[], float] = now, stall_timeout_s: float = 0.5):
        super().__init__(info, stall_timeout_s=stall_timeout_s, clock=clock)
        self.data = np.asarray(data, dtype=float)
        self.ts = timestamps if timestamps is not None else np.arange(self.data.shape[1]) / info.fs
        self.labels = labels
        self.realtime = realtime
        self.chunk = chunk
        self._pos = 0
        self._t0 = 0.0

    def _open(self) -> None:
        self._pos = 0
        self._t0 = self.clock()

    def _close(self) -> None:
        pass

    def _pull(self) -> SignalChunk | None:
        n_total = self.data.shape[1]
        if self._pos >= n_total:
            from exoarm.core.types import ConnectionState
            self._set_state(ConnectionState.ENDED)
            return None
        if self.realtime:
            end = min(n_total, int((self.clock() - self._t0) * self.info.fs))
        else:
            end = min(n_total, self._pos + self.chunk)
        if end <= self._pos:
            return None
        sl = slice(self._pos, end)
        self._pos = end
        return SignalChunk(data=self.data[:, sl].copy(), timestamps=np.asarray(self.ts[sl]), info=self.info,
                           labels=None if self.labels is None else self.labels[sl])


def open_file_source(path: str | Path, origin: SignalOrigin | None = None, **kw) -> ArraySource:
    p = Path(path)
    if p.suffix.lower() in (".edf", ".bdf"):
        data, info, _ = load_edf(p, origin or SignalOrigin.RECORDED)
        return ArraySource(data, info, **kw)
    if p.suffix.lower() == ".csv":
        data, ts, info, labels = load_csv(p, origin)
        return ArraySource(data, info, timestamps=ts, labels=labels, **kw)
    raise ValueError(f"unsupported file type: {p.suffix}")
