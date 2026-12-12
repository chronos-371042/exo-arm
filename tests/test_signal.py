import numpy as np
import pytest

from exoarm.core.clock import VirtualClock
from exoarm.core.types import ChannelType, ConnectionState, Intent, SignalOrigin
from exoarm.filter.spectral import band_powers
from exoarm.signal.base import StreamInfo, detect_counter_gaps, detect_timestamp_gaps
from exoarm.signal.buffer import RingBuffer
from exoarm.signal.file_source import ArraySource, load_csv, open_file_source, write_csv
from exoarm.signal.synthetic import MotorImageryGenerator, SyntheticConfig, SyntheticMISource


def test_ring_buffer_order_and_wrap():
    rb = RingBuffer(2, 10)
    for k in range(3):
        x = np.arange(k * 4, k * 4 + 4, dtype=float)
        rb.push(np.vstack([x, -x]), x)
    d, ts = rb.latest(10)
    assert ts.tolist() == list(range(2, 12))
    assert np.all(d[1] == -d[0])
    with pytest.raises(ValueError):
        rb.latest(11)


def test_gap_detection():
    fs = 100
    ts = np.r_[np.arange(10), np.arange(13, 20)] / fs
    assert detect_timestamp_gaps(ts, fs, None) == 3
    assert detect_counter_gaps(np.array([254, 255, 0, 3]), 253) == 2


def test_streaminfo_validation():
    with pytest.raises(ValueError):
        StreamInfo(250, ("a",), (ChannelType.EEG, ChannelType.EEG), SignalOrigin.REAL, "x")


def test_synthetic_erd_is_contralateral():
    g = MotorImageryGenerator(SyntheticConfig(seed=2, erd_variability=0.0))
    c3, c4 = g.ch_names.index("C3"), g.ch_names.index("C4")
    pw = {}
    for it in (Intent.REST, Intent.LEFT_HAND, Intent.RIGHT_HAND):
        g.set_intent(it)
        g.generate(500)
        acc = []
        for _ in range(8):
            x, labels = g.generate(500)
            acc.append(band_powers(x[: g.n_eeg], 250)["mu"])
        pw[it] = np.mean(acc, axis=0)
    # left-hand imagery: C4 (right hemisphere) mu drops relative to rest; right-hand: C3 drops
    assert pw[Intent.LEFT_HAND][c4] < 0.7 * pw[Intent.REST][c4]
    assert pw[Intent.RIGHT_HAND][c3] < 0.7 * pw[Intent.REST][c3]
    assert pw[Intent.LEFT_HAND][c3] > pw[Intent.RIGHT_HAND][c3]


def test_synthetic_source_paced_by_clock_and_tagged():
    clk = VirtualClock()
    src = SyntheticMISource(SyntheticConfig(), clock=clk)
    src.start()
    assert src.read() is None
    clk.advance(0.5)
    ch = src.read()
    assert ch.n_samples == 125 and ch.origin is SignalOrigin.SYNTHETIC
    assert np.allclose(np.diff(ch.timestamps), 1 / 250)


def test_stall_and_gap_reporting():
    clk = VirtualClock()
    src = SyntheticMISource(SyntheticConfig(), clock=clk, stall_timeout_s=0.3)
    src.start()
    clk.advance(0.2); src.read()
    src.paused = True
    clk.advance(0.5)
    assert src.read() is None
    assert src.health.state is ConnectionState.STALLED
    src.paused = False
    clk.advance(0.1)
    ch = src.read()
    assert ch is not None and ch.gap_samples == 125
    assert src.health.state is ConnectionState.STREAMING


def test_csv_roundtrip_keeps_origin(tmp_path):
    g = MotorImageryGenerator(SyntheticConfig())
    x, lab = g.generate(300)
    info = StreamInfo(250.0, g.ch_names, g.ch_types, SignalOrigin.SYNTHETIC, "test")
    p = tmp_path / "rec.csv"
    write_csv(p, x, np.arange(300) / 250, info, lab)
    d, ts, info2, lab2 = load_csv(p)
    assert info2.origin is SignalOrigin.SYNTHETIC
    assert info2.ch_types == info.ch_types
    assert np.allclose(d, x, atol=1e-5) and np.array_equal(lab2, lab)
    # a caller cannot relabel synthetic data as recorded
    with pytest.raises(ValueError):
        load_csv(p, origin=SignalOrigin.RECORDED)


def test_csv_without_origin_refused(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("# fs=250\ntimestamp,C3\n0,1\n0.004,2\n")
    with pytest.raises(ValueError, match="origin"):
        load_csv(p)


def test_array_source_ends(tmp_path):
    info = StreamInfo(100.0, ("C3",), (ChannelType.EEG,), SignalOrigin.RECORDED, "t")
    src = ArraySource(np.zeros((1, 50)), info, realtime=False, chunk=20)
    src.start()
    n = 0
    while (c := src.read()) is not None:
        n += c.n_samples
    assert n == 50 and src.health.state is ConnectionState.ENDED


def test_brainflow_synthetic_board_streams():
    pytest.importorskip("brainflow")
    import time
    from exoarm.signal.brainflow_source import BrainFlowSource
    src = BrainFlowSource()
    assert src.info.origin is SignalOrigin.SYNTHETIC
    src.start()
    try:
        time.sleep(0.6)
        ch = src.read()
        assert ch is not None and ch.n_samples > 50 and ch.data.shape[0] == src.info.n_channels
    finally:
        src.stop()


def test_edf_load(tmp_path):
    mne = pytest.importorskip("mne")
    info = mne.create_info(["C3", "C4"], 160.0, "eeg")
    raw = mne.io.RawArray(np.random.default_rng(0).standard_normal((2, 1600)) * 1e-5, info, verbose="ERROR")
    p = tmp_path / "t.edf"
    mne.export.export_raw(str(p), raw, fmt="edf", verbose="ERROR")
    src = open_file_source(p, realtime=False)
    assert src.info.origin is SignalOrigin.RECORDED and src.info.fs == 160.0
    src.start()
    c = src.read()
    assert np.abs(c.data).max() > 1.0   # converted to µV
