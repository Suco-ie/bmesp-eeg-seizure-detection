"""Zero-phase Butterworth band-pass preprocessing."""

from __future__ import annotations

import numpy as np
from scipy import signal


FS_HZ = 173.61
LOW_CUT_HZ = 0.5
HIGH_CUT_HZ = 40.0
FILTER_ORDER = 4


def design_bandpass(
    fs: float = FS_HZ,
    low_hz: float = LOW_CUT_HZ,
    high_hz: float = HIGH_CUT_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Return second-order sections for the fixed analysis filter."""

    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Cut-offs must lie strictly inside the Nyquist interval.")
    return signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


def bandpass_filter(
    signals: np.ndarray,
    fs: float = FS_HZ,
    low_hz: float = LOW_CUT_HZ,
    high_hz: float = HIGH_CUT_HZ,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Filter the final axis forward and backward, preserving phase."""

    x = np.asarray(signals, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 178:
        raise ValueError(f"Expected segments x 178 samples, got {x.shape}.")
    sos = design_bandpass(fs, low_hz, high_hz, order)
    filtered = signal.sosfiltfilt(sos, x, axis=-1)
    # A one-second segment is too short for a 0.5 Hz high-pass alone to make
    # every segment mean exactly zero.  Remove the residual segment offset so
    # amplitude features describe oscillation about the segment's own mean.
    filtered = filtered - np.mean(filtered, axis=1, keepdims=True)
    if filtered.shape != x.shape or not np.isfinite(filtered).all():
        raise ValueError("Filtering produced invalid output.")
    return filtered


def preprocessing_metadata() -> dict:
    """Describe the preprocessing in a serializable form."""

    return {
        "type": "zero-phase Butterworth band-pass",
        "implementation": "scipy.signal.butter(output='sos') + scipy.signal.sosfiltfilt",
        "sampling_frequency_hz": FS_HZ,
        "low_cut_hz": LOW_CUT_HZ,
        "high_cut_hz": HIGH_CUT_HZ,
        "prototype_order": FILTER_ORDER,
        "forward_backward": True,
        "segment_mean_after_filtering": "numerically zero (per-segment mean subtraction after filtering)",
        "artifact_rejection": "none; all validated segments were retained",
    }

