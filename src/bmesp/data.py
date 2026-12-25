"""Dataset loading, integrity checks, and recording-group reconstruction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


DEFAULT_DATA = Path("data/raw/Epileptic Seizure Recognition.csv")
EXPECTED_SHAPE = (11500, 180)
EXPECTED_CLASS_COUNTS = {1: 2300, 2: 2300, 3: 2300, 4: 2300, 5: 2300}


@dataclass(frozen=True)
class Cohort:
    """Validated EEG matrix plus labels and reconstructed recording groups."""

    signals: np.ndarray
    labels: np.ndarray
    binary: np.ndarray
    groups: np.ndarray
    chunks: np.ndarray
    segment_ids: np.ndarray


_ID_PATTERN = re.compile(r"^(X\d+)\.(V\d+)(?:\.(\d+))?$")


def reconstruct_recording_groups(segment_ids: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Recover 500 recording groups from the Kaggle mirror's identifier column.

    Each valid identifier has the form ``X<chunk>.<version>`` or
    ``X<chunk>.<version>.<suffix>``.  There are 23 chunks per recording.  A
    suffix shared by an identifier identifies the same recording.  The few
    records without a suffix are distinguished by their version token.  These
    strings are provenance metadata only and are never supplied to a model.
    """

    if len(segment_ids) != EXPECTED_SHAPE[0]:
        raise ValueError(f"Expected 11,500 identifiers, got {len(segment_ids)}.")

    groups: list[str] = []
    chunks: list[int] = []
    for raw in segment_ids.astype(str):
        match = _ID_PATTERN.fullmatch(raw.strip())
        if match is None:
            raise ValueError(f"Unexpected segment identifier: {raw!r}")
        chunk, version, suffix = match.groups()
        chunks.append(int(chunk[1:]))
        if suffix is not None:
            groups.append(f"suffix_{int(suffix):03d}")
        else:
            # V1 without a suffix is one non-seizure recording; V11--V14 are
            # the four suffix-less recordings of raw classes 4, 3, 2, 1.
            groups.append(f"{version}_no_suffix")
    return np.asarray(groups, dtype=object), np.asarray(chunks, dtype=np.int16)


def load_cohort(csv_path: str | Path = DEFAULT_DATA) -> Cohort:
    """Load the CSV, validate its structure, and return model-ready arrays."""

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See README: run scripts/download_data.py first."
        )
    frame = pd.read_csv(path)
    if frame.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected shape {EXPECTED_SHAPE}, got {frame.shape}.")

    signal_columns = [f"X{i}" for i in range(1, 179)]
    missing = [name for name in ["Unnamed", "y", *signal_columns] if name not in frame]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    if frame.isna().any().any():
        raise ValueError("The dataset contains missing values.")

    signals = frame[signal_columns].to_numpy(dtype=np.float64, copy=True)
    labels = frame["y"].to_numpy(dtype=np.int8, copy=True)
    if not np.isfinite(signals).all():
        raise ValueError("Non-finite amplitude detected.")
    if not np.array_equal(np.unique(labels), np.arange(1, 6, dtype=np.int8)):
        raise ValueError("Expected raw labels 1, 2, 3, 4, and 5.")
    counts = dict(zip(*np.unique(labels, return_counts=True)))
    if {int(k): int(v) for k, v in counts.items()} != EXPECTED_CLASS_COUNTS:
        raise ValueError(f"Unexpected raw-class counts: {counts}")

    segment_ids = frame["Unnamed"].astype(str).to_numpy()
    groups, chunks = reconstruct_recording_groups(frame["Unnamed"])

    # Structural checks underpinning the recording-disjoint evaluation.
    table = pd.DataFrame({"group": groups, "chunk": chunks, "label": labels})
    sizes = table.groupby("group").size()
    purity = table.groupby("group")["label"].nunique()
    unique_chunks = table.groupby("group")["chunk"].nunique()
    if not (len(sizes) == 500 and (sizes == 23).all()):
        raise ValueError("Recording reconstruction failed: expected 500 groups x 23.")
    if not (purity == 1).all() or not (unique_chunks == 23).all():
        raise ValueError("A reconstructed recording mixes labels or repeats a chunk.")
    if len(np.unique(segment_ids)) != len(segment_ids):
        raise ValueError("Segment identifiers are not unique.")

    binary = (labels == 1).astype(np.int8)
    return Cohort(signals, labels, binary, groups, chunks, segment_ids)


def dataset_summary(cohort: Cohort) -> dict:
    """Return JSON-friendly descriptive statistics."""

    group_table = pd.DataFrame({"group": cohort.groups, "label": cohort.labels})
    return {
        "segments": int(len(cohort.labels)),
        "samples_per_segment": int(cohort.signals.shape[1]),
        "sampling_frequency_hz": 173.61,
        "nominal_segment_duration_s": float(cohort.signals.shape[1] / 173.61),
        "raw_class_counts": {str(k): int(v) for k, v in zip(*np.unique(cohort.labels, return_counts=True))},
        "binary_counts": {"non_seizure": int((cohort.binary == 0).sum()), "seizure": int((cohort.binary == 1).sum())},
        "seizure_prevalence": float(cohort.binary.mean()),
        "recordings": int(len(np.unique(cohort.groups))),
        "segments_per_recording": sorted({int(v) for v in group_table.groupby("group").size()}),
        "recordings_by_raw_class": {str(int(k)): int(v) for k, v in group_table.drop_duplicates("group")["label"].value_counts().sort_index().items()},
        "missing_values": int(np.isnan(cohort.signals).sum()),
        "duplicate_identifiers": int(len(cohort.segment_ids) - len(np.unique(cohort.segment_ids))),
        "minimum_amplitude": float(cohort.signals.min()),
        "maximum_amplitude": float(cohort.signals.max()),
    }

