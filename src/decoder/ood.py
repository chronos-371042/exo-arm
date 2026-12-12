"""Out-of-distribution detection on the Riemannian manifold of covariance matrices.

A window whose covariance is far (in affine-invariant Riemannian distance) from
every class mean seen in calibration is treated as unknown -> REJECT, regardless
of what the classifier's probabilities say (classifiers are over-confident on
inputs unlike their training data).
"""
from __future__ import annotations

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.geometry.distance import distance_riemann
from pyriemann.geometry.mean import mean_riemann
from sklearn.base import BaseEstimator

from exoarm.decoder.pipelines import CausalBandpass, ChannelPicker, EOGRegressor, Recentering


class RiemannianOOD(BaseEstimator):
    def __init__(self, fs=250.0, pad=0, eeg_idx=(), eog_idx=(), band=(8.0, 30.0), recenter=False,
                 reference_label=None):
        self.fs, self.pad, self.eeg_idx, self.eog_idx, self.band = fs, pad, eeg_idx, eog_idx, band
        self.recenter, self.reference_label = recenter, reference_label

    def _raw_covs(self, X):
        Z = self.eog_.transform(X)
        Z = ChannelPicker(self.eeg_idx).transform(Z)
        Z = CausalBandpass(self.fs, self.band, self.pad).transform(Z)
        return Covariances(estimator="oas").transform(Z)

    def _covs(self, X):
        C = self._raw_covs(X)
        rc = getattr(self, "rc_", None)
        return rc.transform(C) if rc is not None else C

    def set_reference(self, X_unlabelled) -> None:
        """Session adaptation: re-center with unlabelled rest windows of the new session."""
        if getattr(self, "rc_", None) is None:
            raise ValueError("this OOD detector was not trained with re-centering")
        self.rc_.set_reference(self._raw_covs(X_unlabelled))

    def fit(self, X, y):
        self.eog_ = EOGRegressor(self.eog_idx, self.eeg_idx).fit(X)
        C = self._raw_covs(X)
        self.rc_ = Recentering(self.reference_label).fit(C, y) if self.recenter else None
        C = self.rc_.transform(C) if self.rc_ is not None else C
        self.classes_ = np.unique(y)
        self.means_ = np.stack([mean_riemann(C[y == k]) for k in self.classes_])
        d = self._min_dist(C)
        self.mu_, self.sd_ = float(np.mean(np.log(d))), float(np.std(np.log(d)) + 1e-9)
        return self

    def _min_dist(self, C):
        return np.array([min(distance_riemann(c, m) for m in self.means_) for c in C])

    def zscore(self, X) -> np.ndarray:
        return (np.log(self._min_dist(self._covs(X))) - self.mu_) / self.sd_

    def covariances(self, X) -> np.ndarray:
        return self._covs(X)
