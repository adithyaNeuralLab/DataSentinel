"""Tests for all six DataSentinel reliability analyzers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datasentinel import Severity, analyze


class TestReliabilityAnalyzers(unittest.TestCase):
    def test_clean_dataset_scores_high_and_reliable(self) -> None:
        rng = np.random.default_rng(123)
        n = 300
        train_df = pd.DataFrame(
            {
                "f1": rng.normal(0.0, 1.0, size=n),
                "f2": rng.normal(10.0, 2.5, size=n),
                "cat": rng.choice(["alpha", "beta", "gamma"], size=n, p=[0.5, 0.3, 0.2]),
                "target": rng.choice([0, 1], size=n, p=[0.6, 0.4]),
            }
        )
        test_df = pd.DataFrame(
            {
                "f1": rng.normal(0.0, 1.0, size=n),
                "f2": rng.normal(10.0, 2.5, size=n),
                "cat": rng.choice(["alpha", "beta", "gamma"], size=n, p=[0.5, 0.3, 0.2]),
                "target": rng.choice([0, 1], size=n, p=[0.6, 0.4]),
            }
        )
        report = analyze(test_df, reference=train_df, target="target")
        self.assertGreaterEqual(report.overall_score, 85.0)
        self.assertTrue(report.is_reliable())
        high_or_crit = [i for i in report.issues if i.severity in (Severity.HIGH, Severity.CRITICAL)]
        self.assertEqual(high_or_crit, [])

    def test_data_quality_issues(self) -> None:
        n = 60
        df = pd.DataFrame(
            {
                "mostly_missing": [np.nan] * 45 + list(range(15)),
                "const": [7] * n,
                "has_inf": [1.0, np.inf, -np.inf] + [2.0] * (n - 3),
                "sentinel_str": ["N/A", "?", "ok"] * 20,
                "target": [0, 1] * 30,
            }
        )
        # Add an empty row
        df.loc[len(df)] = [np.nan, np.nan, np.nan, np.nan, np.nan]
        report = analyze(df, target="target", checks=["quality"])
        codes = {i.code for i in report.issues}
        self.assertIn("EMPTY_ROWS", codes)
        self.assertIn("HIGH_MISSING_COLUMNS", codes)
        self.assertIn("CONSTANT_COLUMNS", codes)
        self.assertIn("INFINITE_VALUES", codes)
        self.assertIn("SENTINEL_PLACEHOLDERS", codes)
        self.assertIn("MISSING_TARGET", codes)

    def test_distribution_shifts(self) -> None:
        rng = np.random.default_rng(10)
        ref = pd.DataFrame(
            {
                "num": rng.normal(0.0, 1.0, size=250),
                "cat": rng.choice(["A", "B"], size=250, p=[0.9, 0.1]),
                "target": rng.choice([0, 1], size=250, p=[0.8, 0.2]),
            }
        )
        cur = pd.DataFrame(
            {
                "num": rng.normal(4.5, 1.0, size=250),
                "cat": rng.choice(["A", "B", "NEW_CAT"], size=250, p=[0.1, 0.4, 0.5]),
                "target": rng.choice([0, 1], size=250, p=[0.2, 0.8]),
            }
        )
        report = analyze(cur, reference=ref, target="target", checks=["shift"])
        codes = {i.code for i in report.issues}
        self.assertIn("NUMERIC_DISTRIBUTION_SHIFT", codes)
        self.assertIn("CATEGORICAL_DISTRIBUTION_SHIFT", codes)
        self.assertIn("UNSEEN_CATEGORIES", codes)
        self.assertIn("TARGET_PRIOR_SHIFT", codes)
        self.assertIn("MULTIVARIATE_COVARIATE_SHIFT", codes)

    def test_outliers_univariate_and_multivariate(self) -> None:
        rng = np.random.default_rng(99)
        n = 150
        x1 = rng.normal(10.0, 1.0, size=n)
        x2 = x1 * 2.0 + rng.normal(0.0, 0.3, size=n)
        # Inject extreme univariate and multivariate anomalies
        x1[:8] = 150.0
        x2[8:14] = -120.0
        df = pd.DataFrame({"x1": x1, "x2": x2})
        report = analyze(df, checks=["outliers"])
        codes = {i.code for i in report.issues}
        self.assertIn("SEVERE_UNIVARIATE_OUTLIERS", codes)
        self.assertIn("MULTIVARIATE_OUTLIERS", codes)

    def test_duplicates_exact_conflicting_and_text_near_dup(self) -> None:
        rows = [
            {"f1": 1.0, "f2": "a", "text": "Machine learning model reliability evaluation framework.", "target": 0},
            {"f1": 1.0, "f2": "a", "text": "Machine learning model reliability evaluation framework.", "target": 0},
            {"f1": 1.0, "f2": "a", "text": "Machine learning model reliability evaluation framework.", "target": 1},
            {"f1": 2.0, "f2": "b", "text": "Machine learning model reliability evaluation frameworks!", "target": 1},
            {"f1": 3.0, "f2": "c", "text": "Completely unrelated astronomical telescope observation log.", "target": 0},
            {"f1": 4.0, "f2": "d", "text": "Another distinct cooking recipe for sourdough bread baking.", "target": 1},
            {"f1": 5.0, "f2": "e", "text": "Quantum computing error correction surface code benchmark.", "target": 0},
        ]
        df = pd.DataFrame(rows)
        report = analyze(df, target="target", checks=["duplicates"])
        codes = {i.code for i in report.issues}
        self.assertIn("EXACT_DUPLICATES", codes)
        self.assertIn("CONFLICTING_LABEL_DUPLICATES", codes)
        self.assertIn("TEXT_NEAR_DUPLICATES", codes)

    def test_data_leakage_cross_split_group_temporal_and_target(self) -> None:
        rng = np.random.default_rng(5)
        n = 80
        y = rng.integers(0, 2, size=n)
        ref = pd.DataFrame(
            {
                "patient_id": [f"p_{i}" for i in range(n)],
                "timestamp": pd.date_range("2025-01-01", periods=n, freq="D"),
                "x1": rng.normal(size=n),
                "leaked_outcome": y * 10.0 + rng.normal(0, 0.01, size=n),
                "target": y,
            }
        )
        # Evaluation split shares rows, groups, and overlaps timestamps in the past
        cur = ref.iloc[:15].copy()
        report = analyze(
            cur,
            reference=ref,
            target="target",
            time_col="timestamp",
            group_col="patient_id",
            checks=["leakage"],
        )
        codes = {i.code for i in report.issues}
        self.assertIn("TRAIN_TEST_ROW_LEAKAGE", codes)
        self.assertIn("GROUP_LEAKAGE", codes)
        self.assertIn("TEMPORAL_SPLIT_LEAKAGE", codes)
        self.assertIn("POTENTIAL_TARGET_LEAKAGE", codes)
        self.assertFalse(report.is_reliable())

    def test_feature_inconsistencies(self) -> None:
        ref = pd.DataFrame(
            {
                "price_str": ["$100", "$200", "$300", "$400", "$500"] * 6,
                "gender": ["Male", "Female", "Male", "Female", "Male"] * 6,
                "height_m": [1.75, 1.68, 1.80, 1.65, 1.72] * 6,
                "height_dup": [1.75, 1.68, 1.80, 1.65, 1.72] * 6,
                "age": [25, 30, 40, 35, 22] * 6,
                "event_time": pd.date_range("2025-01-01", periods=30, freq="D").astype(str),
            }
        )
        cur = pd.DataFrame(
            {
                "price_str": ["$100", "$200", 300, "$400", "$500"] * 6,  # mixed str + int
                "gender": ["Male", " male ", "FEMALE", "female", "MALE"] * 6,  # case/whitespace
                "height_m": [175.0, 168.0, 180.0, 165.0, 172.0] * 6,  # cm instead of m (100x jump)
                "height_dup": [175.0, 168.0, 180.0, 165.0, 172.0] * 6,  # collinear
                "age": [25, -5, 40, 35, 22] * 6,  # negative age
                "event_time": ["2025-02-05", "2025-01-02", "01/15/2025"] * 10,  # out of order + mixed format
            }
        )
        report = analyze(cur, reference=ref, time_col="event_time", checks=["inconsistencies"])
        codes = {i.code for i in report.issues}
        self.assertIn("MIXED_DATA_TYPES", codes)
        self.assertIn("NUMERIC_AS_STRING", codes)
        self.assertIn("CASING_WHITESPACE_INCONSISTENCY", codes)
        self.assertIn("UNIT_SCALE_MISMATCH", codes)
        self.assertIn("UNEXPECTED_NEGATIVE_VALUES", codes)
        self.assertIn("REDUNDANT_COLLINEAR_FEATURES", codes)
        self.assertIn("NON_MONOTONIC_TIMESTAMPS", codes)


if __name__ == "__main__":
    unittest.main()
