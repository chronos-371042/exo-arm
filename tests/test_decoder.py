import numpy as np
import pytest

from exoarm.calibration.dataset import (EpochSet, Event, Recording, assert_no_leak, epochs_from_recordings,
                                        grouped_folds, split_by_session)
from exoarm.calibration.drift import Recentering, epoch_covariances, session_shift
from exoarm.calibration.profile import cross_validate, load_profile, save_profile
from exoarm.core.clock import VirtualClock
from exoarm.core.types import ChannelType, Intent, SignalOrigin
from exoarm.decoder.online import DecoderConfig, OnlineDecoder
from exoarm.decoder.pipelines import PIPELINES, build_pipeline
from exoarm.evaluation.metrics import REJECT, apply_rejection, rejection_report
from exoarm.signal.base import StreamInfo
from exoarm.signal.synthetic import SyntheticConfig, SyntheticMISource

CLASSES = ("rest", "left_hand", "right_hand")


def _recording(seed=0, session="s1", n_trials=10, origin=SignalOrigin.SYNTHETIC):
    """Fast cue-locked synthetic recording (generator driven directly)."""
    from exoarm.signal.synthetic import MotorImageryGenerator
    g = MotorImageryGenerator(SyntheticConfig(seed=seed, session=int(session[1:])))
    rng = np.random.default_rng(seed + 100)
    order = rng.permutation(np.repeat(np.arange(3), n_trials))
    data, events, pos = [], [], 0
    for k, c in enumerate(order):
        g.set_intent(Intent.REST)
        x, _ = g.generate(500); data.append(x); pos += 500
        g.set_intent(Intent(CLASSES[c]))
        x, _ = g.generate(1000); data.append(x)
        events.append(Event(pos, 1000, CLASSES[c], k)); pos += 1000
    info = StreamInfo(250.0, g.ch_names, g.ch_types, origin, "test")
    return Recording(np.concatenate(data, 1), info, events, "u", session)


@pytest.fixture(scope="module")
def es():
    return epochs_from_recordings([_recording(0, "s1"), _recording(0, "s2")], CLASSES, step_s=0.5)


def test_epochs_have_pad_and_trial_groups(es):
    assert es.X.shape[-1] == 750 and es.pad == 250
    assert len(np.unique(es.trial_id)) == 60       # 30 trials × 2 sessions
    assert len(es) > 60                             # several windows per trial


def test_grouped_folds_never_split_a_trial(es):
    for tr, te in grouped_folds(es, 5):
        assert not set(tr.trial_id) & set(te.trial_id)


def test_leak_detector_catches_overlap(es):
    with pytest.raises(AssertionError):
        assert_no_leak(es, es)


def test_session_split(es):
    tr, te = split_by_session(es, ["s1"], ["s2"])
    assert set(tr.session) == {"s1"} and set(te.session) == {"s2"}


def test_mixing_origins_refused():
    a = _recording(0, "s1")
    b = _recording(0, "s2", origin=SignalOrigin.RECORDED)
    with pytest.raises(ValueError, match="mix"):
        epochs_from_recordings([a, b], CLASSES)


@pytest.mark.parametrize("name", PIPELINES)
def test_pipelines_fit_predict(es, name):
    eeg = [i for i, t in enumerate(es.ch_types) if t is ChannelType.EEG]
    eog = [i for i, t in enumerate(es.ch_types) if t is ChannelType.EOG]
    tr, te = split_by_session(es, ["s1"], ["s2"])
    pipe = build_pipeline(name, es.fs, es.pad, eeg, eog).fit(tr.X, tr.y)
    p = pipe.predict_proba(te.X)
    assert p.shape == (len(te), 3) and np.allclose(p.sum(1), 1, atol=1e-6)
    # synthetic data contain a real (simulated) ERD effect; every pipeline must beat chance
    assert (p.argmax(1) == te.y).mean() > 0.5


def test_permuted_labels_give_chance(es):
    """Guards against leakage: with shuffled labels CV accuracy must be near chance."""
    sh = EpochSet(es.X, np.random.default_rng(0).permutation(es.y), es.classes, es.trial_id, es.session,
                  es.subject, es.fs, es.ch_names, es.ch_types, es.origin, es.pad)
    r = cross_validate(sh, "csp_lda", n_splits=4)
    assert r["classification"]["balanced_accuracy"] < 0.5


def test_rejection_metrics():
    proba = np.array([[0.9, 0.05, 0.05], [0.4, 0.35, 0.25], [0.1, 0.8, 0.1]])
    p = apply_rejection(proba, 0.7, 0.1)
    assert p.tolist() == [0, REJECT, 1]
    r = rejection_report([0, 1, 2], p, list(CLASSES))
    assert r["rejection_rate"] == pytest.approx(1 / 3)
    assert r["false_action_rate"] == pytest.approx(1 / 3)      # true right_hand decoded as left_hand
    assert r["rest_false_positive_rate"] == 0.0


def test_drift_and_recentering(es):
    a, b = es.subset(es.session == "s1"), es.subset(es.session == "s2")
    d = session_shift(a, b)
    assert d["riemann_distance_between_means"] > 0
    C = epoch_covariances(b)
    rc = Recentering().fit(C)
    from pyriemann.geometry.mean import mean_riemann
    assert np.allclose(mean_riemann(rc.transform(C)), np.eye(C.shape[1]), atol=1e-3)


def test_profile_save_load_and_integrity(tmp_path, synthetic_profile):
    d = save_profile(synthetic_profile, tmp_path)
    p = load_profile(tmp_path / "synthetic-user")
    assert p.meta.classes == list(CLASSES) and p.origin is SignalOrigin.SYNTHETIC
    blob = (d / "model.pkl").read_bytes()
    (d / "model.pkl").write_bytes(blob[:-1] + bytes([blob[-1] ^ 1]))
    with pytest.raises(ValueError, match="integrity"):
        load_profile(d)


def test_profile_refuses_origin_mismatch(synthetic_profile):
    class FakeReal(SyntheticMISource):
        pass
    src = FakeReal(SyntheticConfig(seed=7))
    src.info = StreamInfo(src.info.fs, src.info.ch_names, src.info.ch_types, SignalOrigin.REAL, "x")
    with pytest.raises(ValueError, match="origin"):
        OnlineDecoder(synthetic_profile, src)


def _decoder(profile, intent_fn, **src_kw):
    clk = VirtualClock()
    src = SyntheticMISource(SyntheticConfig(seed=7, **src_kw), schedule=intent_fn, clock=clk)
    src.start()
    dec = OnlineDecoder(profile, src, DecoderConfig(confidence_threshold=0.6, margin_threshold=0.1))
    return dec, src, clk


def _run(dec, clk, seconds):
    out = []
    for _ in range(int(seconds / 0.05)):
        clk.advance(0.05)
        out += dec.poll()
    return out


def test_online_decoder_outputs_annotated_estimates(synthetic_profile):
    dec, src, clk = _decoder(synthetic_profile, lambda t: Intent.RIGHT_HAND)
    ests = _run(dec, clk, 8.0)
    assert len(ests) == pytest.approx(32, abs=1)                 # 4 Hz
    first = ests[:4]
    assert all(e.rejected for e in first)                         # filter settling / not enough data
    later = [e for e in ests[16:] if not e.rejected]
    assert later, "decoder never produced a decision"
    for e in ests:
        assert 0 <= e.confidence <= 1 and 0 <= e.quality <= 1 and e.latency_s >= 0
        assert e.origin is SignalOrigin.SYNTHETIC
    assert np.mean([e.intent is Intent.RIGHT_HAND for e in later]) > 0.6


def test_online_decoder_rejects_on_artifacts_and_stall(synthetic_profile):
    dec, src, clk = _decoder(synthetic_profile, lambda t: Intent.LEFT_HAND)
    _run(dec, clk, 4.0)
    src.gen.inject("emg", 2.0)
    ests = _run(dec, clk, 1.5)
    assert all(e.rejected for e in ests[2:]), [e.reject_reason for e in ests]
    assert any("quality" in (e.reject_reason or "") for e in ests)
    _run(dec, clk, 4.0)
    src.paused = True
    ests = _run(dec, clk, 2.0)
    assert ests[-1].rejected and "stream" in ests[-1].reject_reason


def test_online_decoder_rejects_unknown_input(synthetic_profile):
    dec, src, clk = _decoder(synthetic_profile, lambda t: Intent.REST)
    _run(dec, clk, 4.0)
    # a signal regime never seen in calibration, but within amplitude limits (quality passes)
    src.gen.cfg.background_uv *= 3
    src.gen.cfg.mu_uv *= 0.2
    ests = _run(dec, clk, 4.0)
    assert all(e.rejected and e.reject_reason.startswith("out-of-distribution") for e in ests[-8:])


# ------------------------------------------------------------- session adaptation
@pytest.fixture(scope="module")
def adaptive_profile():
    """rc_tangent_space_lr profile calibrated on synthetic session 0 (fast generator path)."""
    from exoarm.calibration.profile import train_profile
    rec = _recording(3, "s0", n_trials=14)
    es0 = epochs_from_recordings([rec], CLASSES, step_s=0.5)
    return train_profile(es0, "adaptive-user", "rc_tangent_space_lr", validate=False)


def _cross_session_decoder(profile, schedule, session=1):
    clk = VirtualClock()
    src = SyntheticMISource(SyntheticConfig(seed=3, session=session, run=1, blink_rate_hz=0, emg_rate_hz=0),
                            schedule=schedule, clock=clk)
    src.start()
    return OnlineDecoder(profile, src, DecoderConfig()), src, clk


def test_rc_pipeline_without_adaptation_equals_base(es):
    eeg = [i for i, t in enumerate(es.ch_types) if t is ChannelType.EEG]
    a = build_pipeline("tangent_space_lr", es.fs, es.pad, eeg, (), n_classes=3).fit(es.X, es.y)
    b = build_pipeline("rc_tangent_space_lr", es.fs, es.pad, eeg, (), n_classes=3, reference_label=0).fit(es.X, es.y)
    assert np.array_equal(a.predict(es.X), b.predict(es.X))


def test_session_adaptation_gates_and_recovers(adaptive_profile):
    # new session: without adaptation the shift makes (nearly) everything out-of-distribution
    dec, src, clk = _cross_session_decoder(adaptive_profile, lambda t: Intent.REST)
    ests = _run(dec, clk, 12.0)[12:]
    ood = np.mean([(e.reject_reason or "").startswith("out-of-distribution") for e in ests])
    assert ood > 0.8, [e.reject_reason for e in ests]
    # adaptation: everything is rejected while collecting the unlabelled rest baseline
    original_ref = adaptive_profile.pipeline.named_steps["recenter"].reference_.copy()
    dec.begin_adaptation(20.0)
    during = []
    while dec.adapting and clk() < 120:
        during += _run(dec, clk, 1.0)
    assert not dec.adapting and dec.adaptation["state"] == "done"
    done = next(i for i, e in enumerate(during) if e.reject_reason == "session adaptation completed")
    assert all(e.rejected for e in during[:done + 1])
    assert any("adaptation in progress" in (e.reject_reason or "") for e in during)
    # stored profile object is not modified (decoder adapted a deep copy)
    assert np.array_equal(adaptive_profile.pipeline.named_steps["recenter"].reference_, original_ref)
    # after adaptation the same session is decodable again
    src.schedule = lambda t: Intent.RIGHT_HAND
    after = _run(dec, clk, 16.0)[16:]
    ood_after = np.mean([(e.reject_reason or "").startswith("out-of-distribution") for e in after])
    hits = np.mean([e.intent is Intent.RIGHT_HAND for e in after])
    assert ood_after < 0.3 and hits > 0.4, (ood_after, hits)


def test_adaptation_refused_for_non_adaptive_profile(synthetic_profile):
    dec, _, _ = _decoder(synthetic_profile, lambda t: Intent.REST)
    with pytest.raises(ValueError, match="not adaptive"):
        dec.begin_adaptation(10.0)


def test_epoching_refuses_to_drop_a_class_silently():
    rec = _recording(0, "s1", n_trials=3)
    rec.events.append(Event(10, 100, "rest", 999))          # far too short for tmin + window
    rec.events = [e for e in rec.events if e.label != "rest" or e.trial_id == 999]
    with pytest.raises(ValueError, match="no event fits"):
        epochs_from_recordings([rec], CLASSES)
