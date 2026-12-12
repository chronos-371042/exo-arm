"""Out-of-distribution detection on the Riemannian manifold of covariance matrices.

A window whose covariance is far (in affine-invariant Riemannian distance) from
every class mean seen in calibration is treated as unknown -> REJECT, regardless
of what the classifier's probabilities say (classifiers are over-confident on
inputs unlike their training data).
"""
from __future__ import annotations

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.utils.distance import distance_riemann
from pyriemann.utils.mean import mean_riemann
from sklearn.base import BaseEstimator

from exoarm.decoder.pipelines import CausalBandpass, ChannelPicker, EOGRegressor


class RiemannianOOD(BaseEstimator):
    def __init__(self, fs=250.0, pad=0, eeg_idx=(), eog_idx=(), band=(8.0, 30.0)):
        self.fs, self.pad, self.eeg_idx, self.eog_idx, self.band = fs, pad, eeg_idx, eog_idx, band

    def _covs(self, X):
        Z = self.eog_.transform(X)
        Z = ChannelPicker(self.eeg_idx).transform(Z)
        Z = CausalBandpass(self.fs, self.band, self.pad).transform(Z)
        return Covariances(estimator="oas").transform(Z)

    def fit(self, X, y):
        self.eog_ = EOGRegressor(self.eog_idx, self.eeg_idx).fit(X)
        C = self._covs(X)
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
