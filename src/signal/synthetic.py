"""Synthetic motor-imagery EEG/EOG/EMG generator (SignalOrigin.SYNTHETIC).

Purpose: exercise the *software* end to end (filters, quality gating, decoder
plumbing, safety, closed-loop control) without hardware. It is a crude
phenomenological model: 1/f background + narrow-band mu/beta sources over the
sensorimotor cortices whose amplitude drops (ERD) contralateral to imagined hand
movement, projected to electrodes with a Gaussian spatial kernel, plus optional
blinks, saccades, muscle bursts, mains interference and electrode faults.

Decoding accuracy measured on this data says nothing about decoding real brains.
All outputs are tagged SYNTHETIC and the evaluation module refuses to mix them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import signal as sps

from exoarm.core.types import ChannelType, Intent, SignalOrigin, now
from exoarm.signal.base import SignalChunk, SignalSource, StreamInfo

# 2-D scalp coordinates (arbitrary units; x: left(-) to right(+), y: posterior(-) to anterior(+))
EEG_POS: dict[str, tuple[float, float]] = {
    "Fp1": (-0.25, 0.9), "Fp2": (0.25, 0.9),
    "FC3": (-0.5, 0.3), "FCz": (0.0, 0.3), "FC4": (0.5, 0.3),
    "C5": (-0.75, 0.0), "C3": (-0.5, 0.0), "C1": (-0.25, 0.0), "Cz": (0.0, 0.0),
    "C2": (0.25, 0.0), "C4": (0.5, 0.0), "C6": (0.75, 0.0),
    "CP3": (-0.5, -0.3), "CPz": (0.0, -0.3), "CP4": (0.5, -0.3), "Pz": (0.0, -0.6),
}
EOG_CH = ("VEOG", "HEOG")
EMG_CH = ("EMG",)

# Cortical generators of rhythmic activity
SOURCES = {
    "left_motor": (-0.5, 0.0),    # under C3: right-hand area
    "right_motor": (0.5, 0.0),    # under C4: left-hand area
    "central": (0.0, 0.05),       # vertex: feet area
    "posterior": (0.0, -0.7),     # parietal alpha
}

# Envelope multipliers per (intent, source): <1 = ERD, >1 = ERS
ERD_PATTERN: dict[Intent, dict[str, float]] = {
    Intent.REST: {},
    Intent.LEFT_HAND: {"right_motor": -1.0, "left_motor": +0.15},
    Intent.RIGHT_HAND: {"left_motor": -1.0, "right_motor": +0.15},
    Intent.FEET: {"central": -1.0, "left_motor": +0.2, "right_motor": +0.2},
    Intent.BOTH_HANDS: {"left_motor": -0.9, "right_motor": -0.9},
}


@dataclass
class SyntheticConfig:
    fs: float = 250.0
    seed: int = 0
    session: int = 0                 # changes electrode gains / rhythm power (session drift)
    run: int = 0                     # independent noise realisation within the same session
    background_uv: float = 9.0       # 1/f background RMS
    mu_uv: float = 9.0               # mu source RMS at its peak electrode
    beta_uv: float = 4.0
    erd_depth: float = 0.55          # fractional amplitude drop during imagery
    erd_variability: float = 0.25    # trial-to-trial SD of depth (some trials fail)
    transition_s: float = 0.35       # ERD onset/offset time constant
    spatial_sigma: float = 0.28
    line_noise_uv: float = 1.0
    line_freq: float = 50.0
    blink_rate_hz: float = 0.0       # spontaneous artefact rates (0 = none)
    emg_rate_hz: float = 0.0
    saccade_rate_hz: float = 0.0
    channels: tuple[str, ...] = field(default_factory=lambda: tuple(EEG_POS))


class MotorImageryGenerator:
    """Stateful sample generator: successive `generate` calls are continuous."""

    def __init__(self, cfg: SyntheticConfig | None = None):
        self.cfg = cfg or SyntheticConfig()
        c = self.cfg
        base = c.seed * 1000 + c.session
        self.rng = np.random.default_rng([base, c.run] if c.run else base)
        subj = np.random.default_rng(c.seed)           # subject traits: stable across sessions
        sess = np.random.default_rng(10_000 + c.seed * 97 + c.session)
        self.eeg_names = tuple(c.channels)
        self.ch_names = self.eeg_names + EOG_CH + EMG_CH
        self.ch_types = (tuple([ChannelType.EEG] * len(self.eeg_names))
                         + (ChannelType.EOG,) * len(EOG_CH) + (ChannelType.EMG,))
        n_eeg = len(self.eeg_names)
        self.n_eeg = n_eeg
        pos = np.array([EEG_POS[n] for n in self.eeg_names])
        src = np.array(list(SOURCES.values()))
        d2 = ((pos[:, None, :] - src[None, :, :]) ** 2).sum(-1)
        self.mix = np.exp(-d2 / (2 * c.spatial_sigma ** 2))           # (n_eeg, n_src)
        self.mix *= sess.uniform(0.8, 1.2, size=(n_eeg, 1))            # session electrode gain
        self.mu_freq = subj.uniform(9.5, 11.5) + sess.normal(0, 0.2)
        self.beta_freq = subj.uniform(18.0, 23.0)
        self.src_power = subj.uniform(0.7, 1.3, size=len(SOURCES)) * sess.uniform(0.85, 1.15, size=len(SOURCES))
        self.src_power[list(SOURCES).index("posterior")] *= 1.3
        # background spatial correlation (volume conduction)
        dpos = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
        cov = np.exp(-dpos / (2 * 0.4 ** 2)) + 0.3 * np.eye(n_eeg)
        self.bg_chol = np.linalg.cholesky(cov / cov.diagonal().mean())
        # stateful filters
        b, a = [0.049922035, -0.095993537, 0.050612699, -0.004408786], [1, -2.494956002, 2.017265875, -0.522189400]
        self._pink_ba = (np.array(b), np.array(a))
        self._pink_zi = np.zeros((n_eeg + 2, len(a) - 1))
        n_src = len(SOURCES)
        self._mu_sos = sps.butter(2, [self.mu_freq - 1.2, self.mu_freq + 1.2], "bandpass", fs=c.fs, output="sos")
        self._beta_sos = sps.butter(2, [self.beta_freq - 3, self.beta_freq + 3], "bandpass", fs=c.fs, output="sos")
        self._mu_zi = np.zeros((self._mu_sos.shape[0], 2, n_src))
        self._beta_zi = np.zeros((self._beta_sos.shape[0], 2, n_src))
        self._emg_sos = sps.butter(4, [25, min(110, 0.45 * c.fs)], "bandpass", fs=c.fs, output="sos")
        self._emg_zi = np.zeros((self._emg_sos.shape[0], 2, 1))
        # normalise narrowband filter gain so RMS ~ 1
        self._mu_gain = self._unit_gain(self._mu_sos)
        self._beta_gain = self._unit_gain(self._beta_sos)
        self._emg_gain = self._unit_gain(self._emg_sos)
        self._pink_gain = self._unit_gain_ba(*self._pink_ba)
        self._env = np.ones(n_src)            # current envelope per source
        self._target_env = np.ones(n_src)
        self.intent = Intent.REST
        self.sample_index = 0
        self._pending: list[dict] = []        # scheduled artefacts
        self._faults: dict[str, dict] = {}    # electrode faults: name -> {kind, value}

    def _unit_gain_ba(self, b, a) -> float:
        x = np.random.default_rng(1).standard_normal(int(self.cfg.fs * 20))
        y = sps.lfilter(b, a, x)
        return 1.0 / y[int(self.cfg.fs):].std()

    def _unit_gain(self, sos) -> float:
        x = np.random.default_rng(1).standard_normal(int(self.cfg.fs * 20))
        y = sps.sosfilt(sos, x)
        return 1.0 / y[int(self.cfg.fs):].std()

    # --- control ---------------------------------------------------------
    def set_intent(self, intent: Intent) -> None:
        """Change the simulated mental state. ERD depth varies trial to trial."""
        self.intent = intent
        c = self.cfg
        target = np.ones(len(SOURCES))
        depth = float(np.clip(self.rng.normal(c.erd_depth, c.erd_variability), 0.0, 0.9))
        for name, w in ERD_PATTERN.get(intent, {}).items():
            k = list(SOURCES).index(name)
            target[k] = 1.0 + w * depth if w < 0 else 1.0 + w
        self._target_env = target

    def inject(self, kind: str, duration_s: float = 0.3, amplitude: float | None = None,
               channel: str | None = None) -> None:
        """Schedule an artefact starting at the next generated sample.

        kind: blink | saccade | emg | pop | flat | clip | nan
        """
        self._pending.append({"kind": kind, "start": self.sample_index,
                              "n": max(1, int(duration_s * self.cfg.fs)),
                              "amp": amplitude, "ch": channel})

    def set_fault(self, channel: str, kind: str | None, value: float = 0.0) -> None:
        """Persistent electrode fault: 'flat', 'noisy', 'offset' or None to clear."""
        if kind is None:
            self._faults.pop(channel, None)
        else:
            self._faults[channel] = {"kind": kind, "value": value}

    # --- generation ------------------------------------------------------
    def generate(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (data[n_ch, n] in µV, intent label per sample as int codes)."""
        c = self.cfg
        n_eeg = self.n_eeg
        rng = self.rng
        # envelope: first-order approach to target
        alpha = 1.0 - np.exp(-1.0 / (c.transition_s * c.fs))
        env = np.empty((len(SOURCES), n))
        e = self._env.copy()
        for i in range(n):  # cheap: n_src=4
            e += alpha * (self._target_env - e)
            env[:, i] = e
        self._env = e
        # rhythms
        mu, self._mu_zi = sps.sosfilt(self._mu_sos, rng.standard_normal((n, len(SOURCES))), axis=0, zi=self._mu_zi)
        beta, self._beta_zi = sps.sosfilt(self._beta_sos, rng.standard_normal((n, len(SOURCES))), axis=0, zi=self._beta_zi)
        src = (c.mu_uv * self._mu_gain * mu.T + c.beta_uv * self._beta_gain * beta.T * np.sqrt(env)) * env
        src *= self.src_power[:, None]
        eeg = self.mix @ src
        # background 1/f
        white = rng.standard_normal((n_eeg + 2, n))
        pink, self._pink_zi = sps.lfilter(*self._pink_ba, white, axis=1, zi=self._pink_zi)
        bg = self.bg_chol @ pink[:n_eeg] * (c.background_uv * self._pink_gain)
        eeg = eeg + bg
        t = (self.sample_index + np.arange(n)) / c.fs
        eeg += c.line_noise_uv * np.sin(2 * np.pi * c.line_freq * t + 0.3)
        eog = pink[n_eeg:] * (8.0 * self._pink_gain)
        emg = rng.standard_normal((1, n)) * 2.0
        data = np.vstack([eeg, eog, emg])
        # spontaneous artefacts
        for kind, rate in (("blink", c.blink_rate_hz), ("emg", c.emg_rate_hz), ("saccade", c.saccade_rate_hz)):
            if rate > 0 and rng.random() < 1 - np.exp(-rate * n / c.fs):
                self.inject(kind, duration_s={"blink": 0.3, "emg": 0.6, "saccade": 0.4}[kind])
        self._apply_artifacts(data, n)
        self._apply_faults(data)
        labels = np.full(n, list(Intent).index(self.intent), dtype=np.int16)
        self.sample_index += n
        return data, labels

    def _apply_artifacts(self, data: np.ndarray, n: int) -> None:
        c = self.cfg
        i0 = self.sample_index
        keep = []
        for a in self._pending:
            s, length = a["start"], a["n"]
            lo, hi = max(s, i0), min(s + length, i0 + n)
            if hi <= lo:
                if s + length > i0 + n:
                    keep.append(a)
                continue
            k = np.arange(lo, hi) - s
            seg = slice(lo - i0, hi - i0)
            phase = k / length
            kind = a["kind"]
            if kind == "blink":
                amp = a["amp"] or 180.0
                w = amp * np.sin(np.pi * phase) ** 2
                for name, g in (("VEOG", 1.0), ("Fp1", 0.7), ("Fp2", 0.7), ("FC3", 0.12), ("FCz", 0.15),
                                ("FC4", 0.12), ("C3", 0.04), ("Cz", 0.05), ("C4", 0.04)):
                    if name in self.ch_names:
                        data[self.ch_names.index(name), seg] += g * w
            elif kind == "saccade":
                amp = a["amp"] or 90.0
                w = amp * np.clip(phase * 8, 0, 1)
                for name, g in (("HEOG", 1.0), ("Fp1", 0.3), ("Fp2", -0.3)):
                    if name in self.ch_names:
                        data[self.ch_names.index(name), seg] += g * w
            elif kind == "emg":
                amp = a["amp"] or 35.0
                burst, self._emg_zi = sps.sosfilt(self._emg_sos, self.rng.standard_normal((hi - lo, 1)),
                                                  axis=0, zi=self._emg_zi)
                burst = burst[:, 0] * self._emg_gain * np.sin(np.pi * phase) ** 0.5
                lat = np.array([abs(EEG_POS[nm][0]) + 0.3 if nm in EEG_POS else 0 for nm in self.ch_names])
                gains = np.where(np.array(self.ch_types) == ChannelType.EEG, lat, 0.0)
                gains[self.ch_names.index("EMG")] = 6.0
                data[:, seg] += amp * gains[:, None] * burst[None, :]
            elif kind == "pop":
                ch = self.ch_names.index(a["ch"] or "C3")
                data[ch, seg] += (a["amp"] or 400.0) * np.exp(-k / (0.05 * c.fs))
            elif kind == "clip":
                ch = self.ch_names.index(a["ch"] or "C3")
                data[ch, seg] = a["amp"] or 1000.0
            elif kind == "flat":
                ch = self.ch_names.index(a["ch"] or "C3")
                data[ch, seg] = 0.0
            elif kind == "nan":
                ch = self.ch_names.index(a["ch"] or "C3")
                data[ch, seg] = np.nan
            if s + length > i0 + n:
                keep.append(a)
        self._pending = keep

    def _apply_faults(self, data: np.ndarray) -> None:
        for name, f in self._faults.items():
            i = self.ch_names.index(name)
            if f["kind"] == "flat":
                data[i] = f["value"]
            elif f["kind"] == "noisy":
                data[i] += self.rng.standard_normal(data.shape[1]) * (f["value"] or 80.0)
            elif f["kind"] == "offset":
                data[i] += f["value"] or 500.0


class SyntheticMISource(SignalSource):
    """Real-time-paced streaming wrapper around MotorImageryGenerator.

    `clock` may be a simulated clock so closed-loop tests run faster than real time.
    `schedule` is an optional callable t -> Intent giving the ground-truth mental state.
    """

    def __init__(self, cfg: SyntheticConfig | None = None,
                 schedule: Callable[[float], Intent] | None = None,
                 clock: Callable[[], float] = now, max_chunk_s: float = 1.0,
                 stall_timeout_s: float = 0.5):
        self.gen = MotorImageryGenerator(cfg)
        info = StreamInfo(fs=self.gen.cfg.fs, ch_names=self.gen.ch_names, ch_types=self.gen.ch_types,
                          origin=SignalOrigin.SYNTHETIC, device="exoarm-synthetic-mi")
        super().__init__(info, stall_timeout_s=stall_timeout_s, clock=clock)
        self.schedule = schedule
        self.max_chunk_s = max_chunk_s
        self._t0: float | None = None
        self._emitted = 0
        self.paused = False           # simulate a stalled / disconnected link
        self.drop_next = 0            # simulate dropped samples (gap)

    def _open(self) -> None:
        self._t0 = self.clock()
        self._emitted = 0
        self._lost = 0

    def _close(self) -> None:
        self._t0 = None

    def _pull(self) -> SignalChunk | None:
        fs = self.info.fs
        due = int((self.clock() - self._t0) * fs)
        n = min(due - self._emitted, int(self.max_chunk_s * fs))
        if n <= 0:
            return None
        if self.paused:
            # time passes, samples are lost (as with a real radio link dropping)
            self._emitted += n
            self._lost += n
            self.gen.generate(n)
            return None
        if self.schedule is not None:
            want = self.schedule(self._emitted / fs)
            if want is not self.gen.intent:
                self.gen.set_intent(want)
        data, labels = self.gen.generate(n)
        ts = self._t0 + (self._emitted + np.arange(n)) / fs
        gap, self._lost = self._lost, 0
        if self.drop_next > 0:
            k = min(self.drop_next, n - 1)
            data, ts, labels = data[:, k:], ts[k:], labels[k:]
            gap, self.drop_next = gap + k, self.drop_next - k
        self._emitted += n
        return SignalChunk(data=data, timestamps=ts, info=self.info, gap_samples=gap, labels=labels)
