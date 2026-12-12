"""Motor-imagery classification pipelines (scikit-learn compatible).

Input to every pipeline: padded, broad-filtered epochs (n, n_ch, pad + n_win) as
produced by calibration.dataset / the online ring buffer. The first steps (EOG
regression, channel selection, causal band-pass, pad removal) are part of the
pipeline so that they are fitted only on training folds.

Implemented:  csp_lda, csp_svm, fbcsp_lda, mdm (Riemannian minimum distance to
mean), tangent_space_lr (Riemannian tangent space + logistic regression).
A neural network is intentionally not included; see REPORT.md for the rationale.
"""
from __future__ import annotations

import mne
import numpy as np
from mne.decoding import CSP
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_riemann
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from exoarm.filter.design import causal_filter, design_bandpass

mne.set_log_level("ERROR")

PIPELINES = ("csp_lda", "csp_svm", "fbcsp_lda", "mdm", "tangent_space_lr", "rc_mdm", "rc_tangent_space_lr")
# Pipelines that can be adapted to a new session from unlabelled rest data (Riemannian re-centering).
ADAPTIVE_PIPELINES = ("rc_mdm", "rc_tangent_space_lr")
# Without adaptation rc_* are mathematically identical to mdm / tangent_space_lr (congruence
# invariance of the Riemannian metric), so offline benchmarks loop over the base set only.
BASE_PIPELINES = ("csp_lda", "csp_svm", "fbcsp_lda", "mdm", "tangent_space_lr")
FB_BANDS = ((4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32))


class Recentering(BaseEstimator, TransformerMixin):
    """Riemannian re-centering (Zanini et al. 2018): C -> M^-1/2 C M^-1/2.

    At training time M is the Riemannian mean of the *reference* epochs (the rest
    class if `reference_label` is given and present, otherwise all epochs). In a new
    session `set_reference` replaces M with the mean of unlabelled covariances
    recorded in the same condition (a rest baseline), so the classifier sees data
    whitened the same way as in calibration. No labels of the new session are used.
    """

    def __init__(self, reference_label=None):
        self.reference_label = reference_label

    def fit(self, C, y=None):
        sel = C
        if self.reference_label is not None and y is not None:
            m = np.asarray(y) == self.reference_label
            if m.sum() >= 2:
                sel = C[m]
        self.reference_ = invsqrtm(mean_riemann(sel))
        self.train_reference_ = self.reference_
        self.n_reference_ = len(sel)
        return self

    def set_reference(self, C_unlabelled) -> "Recentering":
        self.reference_ = invsqrtm(mean_riemann(C_unlabelled))
        self.n_reference_ = len(C_unlabelled)
        return self

    def reset_reference(self) -> "Recentering":
        self.reference_ = self.train_reference_
        return self

    def transform(self, C):
        W = self.reference_
        return W @ C @ W


class EOGRegressor(BaseEstimator, TransformerMixin):
    """Fit B on training epochs; remove B·EOG from EEG channels."""

    def __init__(self, eog_idx=(), eeg_idx=()):
        self.eog_idx = eog_idx
        self.eeg_idx = eeg_idx

    def fit(self, X, y=None):
        self.B_ = None
        if len(self.eog_idx) and len(self.eeg_idx):
            E = np.concatenate(list(X[:, list(self.eog_idx)]), axis=1).T
            Y = np.concatenate(list(X[:, list(self.eeg_idx)]), axis=1).T
            self.B_, *_ = np.linalg.lstsq(E - E.mean(0), Y - Y.mean(0), rcond=None)
        return self

    def transform(self, X):
        if self.B_ is None:
            return X
        Y = np.array(X, copy=True)
        Y[:, list(self.eeg_idx)] -= np.einsum("ecn,cd->edn", X[:, list(self.eog_idx)], self.B_)
        return Y


class ChannelPicker(BaseEstimator, TransformerMixin):
    def __init__(self, picks=()):
        self.picks = picks

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, list(self.picks)]


class CausalBandpass(BaseEstimator, TransformerMixin):
    """Causal band-pass of padded epochs, then drop the pad (matches online use)."""

    def __init__(self, fs=250.0, band=(8.0, 30.0), pad=0, order=4):
        self.fs, self.band, self.pad, self.order = fs, band, pad, order

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        sos = design_bandpass(self.fs, *self.band, order=self.order)
        return causal_filter(np.asarray(X, float), sos)[..., self.pad:]


class FilterBankCSP(BaseEstimator, TransformerMixin):
    def __init__(self, fs=250.0, bands=FB_BANDS, pad=0, n_components=4):
        self.fs, self.bands, self.pad, self.n_components = fs, bands, pad, n_components

    def _bands(self):
        return [b for b in self.bands if b[1] < self.fs / 2 - 1]

    def fit(self, X, y):
        self.csps_ = []
        for b in self._bands():
            Xb = CausalBandpass(self.fs, b, self.pad).transform(X)
            self.csps_.append(CSP(n_components=self.n_components, reg="ledoit_wolf", log=True).fit(Xb, y))
        return self

    def transform(self, X):
        feats = [c.transform(CausalBandpass(self.fs, b, self.pad).transform(X))
                 for c, b in zip(self.csps_, self._bands())]
        return np.concatenate(feats, axis=1)


def build_pipeline(name: str, fs: float, pad: int, eeg_idx, eog_idx=(), band=(8.0, 30.0),
                   n_classes: int = 2, seed: int = 0, reference_label=None) -> Pipeline:
    pre = [("eog", EOGRegressor(tuple(eog_idx), tuple(eeg_idx))),
           ("pick", ChannelPicker(tuple(eeg_idx)))]
    bp = ("bandpass", CausalBandpass(fs, tuple(band), pad))
    n_csp = min(8, len(eeg_idx))
    if name == "csp_lda":
        steps = pre + [bp, ("csp", CSP(n_components=n_csp, reg="ledoit_wolf", log=True)),
                       ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]
    elif name == "csp_svm":
        steps = pre + [bp, ("csp", CSP(n_components=n_csp, reg="ledoit_wolf", log=True)),
                       ("scale", StandardScaler()),
                       ("clf", CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, random_state=seed), ensemble=False, cv=3))]
    elif name == "fbcsp_lda":
        k = min(12, 4 * len([b for b in FB_BANDS if b[1] < fs / 2 - 1]))
        steps = pre + [("fbcsp", FilterBankCSP(fs, FB_BANDS, pad, n_components=4)),
                       ("select", SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=seed), k=k)),
                       ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]
    elif name == "mdm":
        steps = pre + [bp, ("cov", Covariances(estimator="oas")), ("clf", MDM(metric="riemann"))]
    elif name == "tangent_space_lr":
        steps = pre + [bp, ("cov", Covariances(estimator="oas")), ("ts", TangentSpace(metric="riemann")),
                       ("clf", LogisticRegression(max_iter=2000))]
    elif name == "rc_mdm":
        steps = pre + [bp, ("cov", Covariances(estimator="oas")), ("recenter", Recentering(reference_label)),
                       ("clf", MDM(metric="riemann"))]
    elif name == "rc_tangent_space_lr":
        steps = pre + [bp, ("cov", Covariances(estimator="oas")), ("recenter", Recentering(reference_label)),
                       ("ts", TangentSpace(metric="riemann")), ("clf", LogisticRegression(max_iter=2000))]
    else:
        raise ValueError(f"unknown pipeline {name!r}; choose from {PIPELINES}")
    return Pipeline(steps)
