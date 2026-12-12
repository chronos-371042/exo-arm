"""Session-to-session signal variability and unsupervised re-centering.

* `session_shift` quantifies how much the signal statistics moved between two
  sessions (Riemannian distance of mean covariances, per-channel log-power change).
* `Recentering` implements Riemannian re-centering (Zanini et al. 2018): each
  session's covariances are whitened by that session's own mean, so a classifier
  trained on re-centred data transfers better. Only *unlabelled* data of the new
  session are needed (e.g. a short rest recording), so no test labels leak.
"""
from __future__ import annotations

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.utils.base import invsqrtm
from pyriemann.utils.distance import distance_riemann
from pyriemann.utils.mean import mean_riemann
from sklearn.base import BaseEstimator, TransformerMixin

from exoarm.calibration.dataset import EpochSet
from exoarm.decoder.pipelines import CausalBandpass


def epoch_covariances(es: EpochSet, band=(8.0, 30.0)) -> np.ndarray:
    eeg = [i for i, t in enumerate(es.ch_types) if t.value == "eeg"]
    Z = CausalBandpass(es.fs, band, es.pad).transform(es.X[:, eeg])
    return Covariances(estimator="oas").transform(Z)


def session_shift(a: EpochSet, b: EpochSet, band=(8.0, 30.0)) -> dict:
    Ca, Cb = epoch_covariances(a, band), epoch_covariances(b, band)
    Ma, Mb = mean_riemann(Ca), mean_riemann(Cb)
    within = float(np.mean([distance_riemann(c, Ma) for c in Ca]))
    between = float(distance_riemann(Ma, Mb))
    pa, pb = np.log(np.diagonal(Ca, axis1=1, axis2=2).mean(0)), np.log(np.diagonal(Cb, axis1=1, axis2=2).mean(0))
    return {"riemann_distance_between_means": between,
            "mean_within_session_dispersion": within,
            "shift_ratio": between / max(within, 1e-9),
            "log_power_change_per_channel": (pb - pa).tolist(),
            "mean_abs_log_power_change": float(np.abs(pb - pa).mean())}


class Recentering(BaseEstimator, TransformerMixin):
    """Whiten covariance matrices by a reference mean: C -> M^-1/2 C M^-1/2."""

    def __init__(self):
        self.reference_ = None

    def fit(self, C, y=None):
        self.reference_ = invsqrtm(mean_riemann(C))
        return self

    def set_reference(self, C_unlabelled) -> "Recentering":
        """Adapt to a new session from unlabelled covariances (no labels used)."""
        return self.fit(C_unlabelled)

    def transform(self, C):
        W = self.reference_
        return W @ C @ W
