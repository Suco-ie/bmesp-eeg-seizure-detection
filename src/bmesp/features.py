"""Vectorized time-domain and spectral feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal, stats

from .preprocessing import FS_HZ


TIME_FEATURES = [
    "mean_abs",
    "rms",
    "median_abs_deviation",
    "skewness",
    "kurtosis",
    "iqr",
    "peak_to_peak",
    "max_abs",
    "crest_factor",
    "form_factor",
    "zero_crossing_rate",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
    "mean_abs_diff",
    "log_teager_mean_abs",
    "log_teager_std",
    "autocorrelation_lag1",
    "energy_entropy",
]

BAND_LIMITS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}

SPECTRAL_FEATURES = [
    "log_total_power",
    *(f"log_{band}_power" for band in BAND_LIMITS),
    *(f"relative_{band}_power" for band in BAND_LIMITS),
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_entropy",
    "spectral_rolloff95_hz",
    "dominant_frequency_hz",
    "spectral_flatness",
    "beta_gamma_to_slow_ratio",
]

ALL_FEATURES = [*TIME_FEATURES, *SPECTRAL_FEATURES]


def _safe_positive_denominator(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, np.finfo(np.float64).tiny)


def extract_time_features(filtered: np.ndarray) -> pd.DataFrame:
    """Compute 19 amplitude, shape, Hjorth, and energy features."""

    x = np.asarray(filtered, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("filtered must have shape (segments, samples)")
    abs_x = np.abs(x)
    eps = np.finfo(np.float64).eps
    rms = np.sqrt(np.mean(x * x, axis=1))
    mean_abs = np.mean(abs_x, axis=1)
    maximum = np.max(abs_x, axis=1)
    q01, q25, q50, q75, q99 = np.percentile(x, [1, 25, 50, 75, 99], axis=1)

    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    var0 = np.var(x, axis=1)
    var1 = np.var(dx, axis=1)
    var2 = np.var(ddx, axis=1)
    mobility = np.sqrt(var1 / _safe_positive_denominator(var0))
    mobility_dx = np.sqrt(var2 / _safe_positive_denominator(var1))
    complexity = mobility_dx / _safe_positive_denominator(mobility)

    teager = x[:, 1:-1] ** 2 - x[:, :-2] * x[:, 2:]
    # A log1p on the absolute magnitude stabilizes heavy right tails while
    # remaining monotone in the magnitude of the Teager energy.
    log_teager_mean = np.log1p(np.abs(np.mean(teager, axis=1)))
    log_teager_std = np.log1p(np.std(teager, axis=1))
    energy = x * x
    energy_p = energy / _safe_positive_denominator(np.sum(energy, axis=1, keepdims=True))
    energy_entropy = -np.sum(energy_p * np.log(np.maximum(energy_p, eps)), axis=1) / np.log(x.shape[1])

    values = {
        "mean_abs": mean_abs,
        "rms": rms,
        "median_abs_deviation": np.median(np.abs(x - q50[:, None]), axis=1),
        "skewness": stats.skew(x, axis=1, bias=True),
        "kurtosis": stats.kurtosis(x, axis=1, fisher=True, bias=True),
        "iqr": q75 - q25,
        "peak_to_peak": np.ptp(x, axis=1),
        "max_abs": maximum,
        "crest_factor": maximum / _safe_positive_denominator(rms),
        "form_factor": rms / _safe_positive_denominator(mean_abs),
        "zero_crossing_rate": np.mean(x[:, :-1] * x[:, 1:] < 0, axis=1),
        "hjorth_activity": var0,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "mean_abs_diff": np.mean(np.abs(dx), axis=1),
        "log_teager_mean_abs": log_teager_mean,
        "log_teager_std": log_teager_std,
        "autocorrelation_lag1": np.sum(x[:, :-1] * x[:, 1:], axis=1) / _safe_positive_denominator(np.sum(x * x, axis=1)),
        "energy_entropy": energy_entropy,
    }
    frame = pd.DataFrame(values)
    if list(frame.columns) != TIME_FEATURES:
        raise AssertionError("Time-feature registry and extractor disagree.")
    return frame


def extract_spectral_features(filtered: np.ndarray, fs: float = FS_HZ) -> pd.DataFrame:
    """Compute band power and distribution-shape features from Welch PSDs."""

    x = np.asarray(filtered, dtype=np.float64)
    freqs, psd = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=128,
        noverlap=64,
        nfft=512,
        detrend=False,
        return_onesided=True,
        scaling="density",
        axis=-1,
    )
    band_mask = (freqs >= 0.5) & (freqs < 40.0)
    f = freqs[band_mask]
    p = psd[:, band_mask]
    tiny = np.finfo(np.float64).tiny
    band_power: dict[str, np.ndarray] = {}
    for name, (lo, hi) in BAND_LIMITS.items():
        mask = (f >= lo) & (f < hi)
        power = np.trapezoid(p[:, mask], f[mask], axis=1)
        band_power[name] = power
    # The five half-open bands partition the analysis range.  Defining total
    # power as their sum makes relative powers close exactly to one.
    total_power = np.sum(np.stack(list(band_power.values()), axis=0), axis=0)
    values: dict[str, np.ndarray] = {"log_total_power": np.log(np.maximum(total_power, tiny))}
    for name, power in band_power.items():
        values[f"log_{name}_power"] = np.log(np.maximum(power, tiny))
    for name, power in band_power.items():
        values[f"relative_{name}_power"] = power / np.maximum(total_power, tiny)

    mass = np.maximum(p, tiny)
    total_mass = np.sum(mass, axis=1)
    centroid = np.sum(mass * f[None, :], axis=1) / total_mass
    bandwidth = np.sqrt(np.sum(mass * (f[None, :] - centroid[:, None]) ** 2, axis=1) / total_mass)
    prob = mass / total_mass[:, None]
    entropy = -np.sum(prob * np.log(prob), axis=1) / np.log(len(f))
    cumulative = np.cumsum(mass, axis=1) / total_mass[:, None]
    rolloff_index = np.argmax(cumulative >= 0.95, axis=1)
    rolloff = f[rolloff_index]
    # Exclude the lowest in-band bin from the dominant-frequency search: the
    # pass-band transition can otherwise dominate an almost-flat spectrum.
    dominant = f[np.argmax(mass[:, 1:], axis=1) + 1]
    flatness = np.exp(np.mean(np.log(mass), axis=1)) / np.mean(mass, axis=1)
    values.update(
        {
            "spectral_centroid_hz": centroid,
            "spectral_bandwidth_hz": bandwidth,
            "spectral_entropy": entropy,
            "spectral_rolloff95_hz": rolloff,
            "dominant_frequency_hz": dominant,
            "spectral_flatness": flatness,
            "beta_gamma_to_slow_ratio": (band_power["beta"] + band_power["gamma"])
            / np.maximum(band_power["delta"] + band_power["theta"], tiny),
        }
    )
    frame = pd.DataFrame(values)
    if list(frame.columns) != SPECTRAL_FEATURES:
        raise AssertionError("Spectral-feature registry and extractor disagree.")
    return frame


def extract_features(filtered: np.ndarray, fs: float = FS_HZ) -> pd.DataFrame:
    """Return the 37-feature matrix in the documented column order."""

    frame = pd.concat([extract_time_features(filtered), extract_spectral_features(filtered, fs)], axis=1)
    if list(frame.columns) != ALL_FEATURES or len(frame) != len(filtered):
        raise AssertionError("Feature matrix does not match the registry.")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Feature extraction produced non-finite values.")
    return frame


def feature_registry() -> pd.DataFrame:
    """Return feature names and their prespecified families for reporting."""

    return pd.DataFrame(
        {
            "feature": ALL_FEATURES,
            "family": ["time"] * len(TIME_FEATURES) + ["spectral"] * len(SPECTRAL_FEATURES),
        }
    )

