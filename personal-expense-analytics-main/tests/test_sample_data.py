"""Checks for the reproducible synthetic sample and its cleaning behavior."""

from pathlib import Path
import sys
import unittest

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from expense_analytics.clean_data import clean_transactions  # noqa: E402
from expense_analytics.create_sample_data import make_synthetic_transactions  # noqa: E402
from expense_analytics.anomaly_model import PurePythonIsolationForest  # noqa: E402
from expense_analytics.features import MODEL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS, engineer_expense_features  # noqa: E402
from expense_analytics.load_data import REQUIRED_COLUMNS  # noqa: E402
from expense_analytics.preprocessing import ExpensePreprocessor  # noqa: E402


class SyntheticSampleTests(unittest.TestCase):
    def test_generator_is_deterministic_and_matches_input_schema(self) -> None:
        first = make_synthetic_transactions()
        second = make_synthetic_transactions()

        self.assertEqual(set(first.columns), REQUIRED_COLUMNS)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 97)
        self.assertTrue(first["Subcategory"].eq("").any())
        self.assertTrue(first["Note"].eq("").any())

    def test_sample_cleans_with_expected_duplicate_review(self) -> None:
        sample = make_synthetic_transactions()
        cleaned, duplicate_review, removed_count = clean_transactions(sample)

        self.assertEqual(removed_count, 1)
        self.assertEqual(len(cleaned), 96)
        self.assertEqual(len(duplicate_review), 2)
        self.assertTrue(cleaned["transaction_date"].notna().all())
        self.assertTrue(cleaned["amount"].gt(0).all())

    def test_sample_runs_through_features_preprocessing_and_model(self) -> None:
        cleaned, _, _ = clean_transactions(make_synthetic_transactions())
        features = engineer_expense_features(cleaned)
        preprocessor = ExpensePreprocessor()
        encoded = preprocessor.fit_transform(features[MODEL_FEATURE_COLUMNS])
        forest = PurePythonIsolationForest(
            n_estimators=5, max_samples=32, contamination=0.05, random_state=42
        ).fit(encoded[NUMERIC_FEATURE_COLUMNS])

        self.assertGreater(len(features), 30)
        self.assertEqual(len(forest.score_samples(encoded[NUMERIC_FEATURE_COLUMNS])), len(features))


if __name__ == "__main__":
    unittest.main()
