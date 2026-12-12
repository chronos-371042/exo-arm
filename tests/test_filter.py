import numpy as np

from exoarm.core.types import SignalOrigin
from exoarm.filter.design import (OnlineFilter, causal_filter, design_bandpass, design_notch, mi_filter_bank)
from exoarm.filter.quality import EOGRegression, QualityAssessor, QualityConfig
from exoarm.filter.spectral import band_powers, fft_spectrum
from exoarm.signal.base import StreamInfo
from exoarm.signal.synthetic import MotorImageryGenerator, SyntheticConfig

FS = 250.0


def test_online_filter_equals_block_filter_and_is_causal():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 2000))
    sos = design_bandpass(FS, 8, 30)
    f = OnlineFilter(sos, 3)
    y = np.concatenate([f.process(x[:, i:i + 37]) for i in range(0, 2000, 37)], axis=1)
    assert np.allclose(y, causal_filter(x, sos))
    # causality: changing the future does not change the past
    x2 = x.copy(); x2[:, 1500:] += 100
    assert np.allclose(causal_filter(x2, sos)[:, :1500], causal_filter(x, sos)[:, :1500])


def test_notch_removes_mains():
    t = np.arange(int(4 * FS)) / FS
    x = np.sin(2 * np.pi * 10 * t) + 2 * np.sin(2 * np.pi * 50 * t) + np.sin(2 * np.pi * 60 * t)
    _, mi = mi_filter_bank(FS, {"notch": [50, 60]})
    y = causal_filter(x[None], mi)[0, int(FS):]
    f, a = fft_spectrum(y, FS)
    amp = lambda f0: a[np.argmin(np.abs(f - f0))]
    assert amp(50) < 0.02 and amp(60) < 0.05 and amp(10) > 0.7
    assert design_notch(100.0, 50.0) is None      # at Nyquist: nothing to design


def test_band_power_identifies_alpha():
    t = np.arange(int(4 * FS)) / FS
    x = 10 * np.sin(2 * np.pi * 10 * t)[None] + np.random.default_rng(0).standard_normal((1, t.size))
    bp = band_powers(x, FS, relative=True)
    assert bp["alpha"][0] > 0.8 and bp["beta"][0] < 0.1


def test_nan_does_not_poison_filter_state():
    f = OnlineFilter(design_bandpass(FS, 8, 30), 1)
    x = np.random.default_rng(0).standard_normal((1, 500))
    x[0, 100] = np.nan
    y = f.process(x)
    assert np.isnan(y[0, 100]) and np.all(np.isfinite(np.delete(y[0], 100)))


def _setup():
    g = MotorImageryGenerator(SyntheticConfig(seed=4))
    info = StreamInfo(FS, g.ch_names, g.ch_types, SignalOrigin.SYNTHETIC, "t")
    broad, _ = mi_filter_bank(FS, {})
    g.generate(500)
    return g, info, broad


def _window(g, broad, n=500, act=None, raw=False):
    """Warm the filter on 250 samples, then apply `act` (artefact), then cut n samples."""
    x0, _ = g.generate(250)
    if act is not None:
        act()
    x1, _ = g.generate(n)
    x = np.concatenate([x0, x1], axis=1)
    y = causal_filter(np.nan_to_num(x), broad)
    y[~np.isfinite(x)] = np.nan
    return (y[:, 250:], x[:, 250:]) if raw else y[:, 250:]


def test_quality_clean_window_ok():
    g, info, broad = _setup()
    rep = QualityAssessor(info).assess(_window(g, broad))
    assert rep.ok and rep.score > 0.9, rep.reasons


def test_quality_detects_artifacts():
    g, info, broad = _setup()
    qa = QualityAssessor(info)
    cases = {
        "emg": lambda: g.inject("emg", 1.5),
        "flat": lambda: g.set_fault("C3", "flat"),
        "nan": lambda: g.inject("nan", 0.2, channel="Cz"),
        "amplitude": lambda: g.inject("pop", 0.3, amplitude=600, channel="C4"),
    }
    for flag, act in cases.items():
        g.set_fault("C3", None)
        w, r = _window(g, broad, act=act, raw=True)
        rep = qa.assess(w, raw=r)
        assert not rep.ok, flag
        assert rep.flags[flag], (flag, rep.reasons)


def test_gap_makes_window_invalid():
    g, info, broad = _setup()
    rep = QualityAssessor(info).assess(_window(g, broad), gap_samples=20, max_gap=5)
    assert not rep.ok and rep.flags["gap"]


def test_blink_removed_by_eog_regression_else_rejected():
    g, info, broad = _setup()
    # fit regression on calibration data containing blinks
    calib = []
    for _ in range(10):
        g.inject("blink")
        x, _ = g.generate(500)
        calib.append(x)
    reg = EOGRegression(info).fit(causal_filter(np.concatenate(calib, 1), broad))
    w = _window(g, broad, act=lambda: g.inject("blink", amplitude=400))
    qa = QualityAssessor(info, QualityConfig())
    raw_rep = qa.assess(w)
    assert raw_rep.flags["blink"] and not raw_rep.ok          # not removed -> suspend
    clean = reg.apply(w)
    rep = qa.assess(w, eog_corrected=clean)
    fp = [info.index(n) for n in ("Fp1", "Fp2")]
    assert np.abs(clean[fp]).max() < 0.35 * np.abs(w[fp]).max()   # blink largely removed
    assert rep.flags["blink"]
