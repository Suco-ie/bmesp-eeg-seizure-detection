"""Fast integrity tests for the reproducible EEG analysis pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bmesp.data import load_cohort
from src.bmesp.features import ALL_FEATURES, SPECTRAL_FEATURES, TIME_FEATURES, extract_features
from src.bmesp.models import classification_metrics
from src.bmesp.preprocessing import bandpass_filter


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cohort = load_cohort(ROOT / "data/raw/Epileptic Seizure Recognition.csv")
        cls.filtered = bandpass_filter(cls.cohort.signals)
        cls.features = extract_features(cls.filtered)

    def test_dataset_integrity(self) -> None:
        self.assertEqual(self.cohort.signals.shape, (11500, 178))
        self.assertEqual(np.bincount(self.cohort.labels)[1:].tolist(), [2300] * 5)
        self.assertEqual(int(self.cohort.binary.sum()), 2300)
        self.assertTrue(np.isfinite(self.cohort.signals).all())

    def test_recording_groups_are_disjoint_blocks(self) -> None:
        unique, counts = np.unique(self.cohort.groups, return_counts=True)
        self.assertEqual(len(unique), 500)
        self.assertTrue(np.all(counts == 23))
        labels = {int(self.cohort.labels[self.cohort.groups == g][0]) for g in unique}
        self.assertEqual(labels, {1, 2, 3, 4, 5})
        for group in unique:
            self.assertEqual(np.unique(self.cohort.labels[self.cohort.groups == group]).size, 1)
            self.assertEqual(np.unique(self.cohort.chunks[self.cohort.groups == group]).size, 23)

    def test_filter_preserves_shape_and_removes_dc(self) -> None:
        self.assertEqual(self.filtered.shape, self.cohort.signals.shape)
        self.assertTrue(np.isfinite(self.filtered).all())
        self.assertLess(float(np.max(np.abs(self.filtered.mean(axis=1)))), 0.5)
        self.assertGreater(float(self.filtered.std()), 0.0)

    def test_feature_contract(self) -> None:
        self.assertEqual(self.features.shape, (11500, len(ALL_FEATURES)))
        self.assertEqual(len(TIME_FEATURES), 19)
        self.assertEqual(len(SPECTRAL_FEATURES), 18)
        self.assertEqual(len(ALL_FEATURES), 37)
        self.assertTrue(np.isfinite(self.features.to_numpy()).all())
        self.assertTrue((self.features["relative_delta_power"] >= 0).all())
        relative_sum = self.features[[f"relative_{band}_power" for band in ("delta", "theta", "alpha", "beta", "gamma")]].sum(axis=1)
        self.assertTrue(np.allclose(relative_sum, 1.0, atol=1e-10))

    def test_metric_arithmetic(self) -> None:
        y = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.8, 0.9, 0.2])
        metrics = classification_metrics(y, scores, threshold=0.5)
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]), (1, 1, 1, 1))
        self.assertAlmostEqual(metrics["sensitivity_recall"], 0.5)
        self.assertAlmostEqual(metrics["specificity"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 0.5)
        self.assertAlmostEqual(metrics["roc_auc"], 0.75)


if __name__ == "__main__":
    unittest.main()

