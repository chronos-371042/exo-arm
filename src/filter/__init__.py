"""FILTER — causal DSP, spectral analysis, artefact detection and signal quality."""
from exoarm.filter.design import OnlineFilter, design_bandpass, design_notch, mi_filter_bank  # noqa: F401
from exoarm.filter.quality import EOGRegression, QualityAssessor, QualityConfig, QualityReport  # noqa: F401
from exoarm.filter.spectral import band_powers, fft_spectrum, psd_welch  # noqa: F401
