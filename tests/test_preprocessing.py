"""Checks the reusable preprocessor with small synthetic rows."""

import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from expense_analytics.preprocessing import ExpensePreprocessor


class ExpensePreprocessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.training_rows = pd.DataFrame(
            {
                "log_amount": [1.0, 3.0],
                "month_sin": [0.0, 0.5],
                "month_cos": [1.0, 0.5],
                "is_weekend": [0, 1],
                "day_of_week": ["Monday", "Saturday"],
                "category": ["Food", "Transportation"],
                "subcategory": [None, "Bus"],
                "payment_mode": ["Cash", "Card"],
            }
        )

    def test_missing_and_unseen_categories_use_unknown_bucket(self) -> None:
        preprocessor = ExpensePreprocessor()
        encoded_training = preprocessor.fit_transform(self.training_rows)

        # The missing training subcategory is represented by the Unknown column.
        self.assertEqual(encoded_training.loc[0, "subcategory__Unknown"], 1)

        new_row = self.training_rows.iloc[[0]].copy()
        new_row.loc[new_row.index[0], "log_amount"] = None
        new_row.loc[new_row.index[0], "category"] = "New grocery category"
        new_row.loc[new_row.index[0], "subcategory"] = ""
        new_row.loc[new_row.index[0], "payment_mode"] = "New payment method"

        encoded_new_row = preprocessor.transform(new_row)
        self.assertEqual(encoded_new_row.iloc[0]["log_amount"], 2.0)
        self.assertEqual(encoded_new_row.iloc[0]["category__Unknown"], 1)
        self.assertEqual(encoded_new_row.iloc[0]["subcategory__Unknown"], 1)
        self.assertEqual(encoded_new_row.iloc[0]["payment_mode__Unknown"], 1)

    def test_exported_preprocessor_reuses_its_learned_state(self) -> None:
        preprocessor = ExpensePreprocessor().fit(self.training_rows)
        restored = ExpensePreprocessor.from_dict(preprocessor.to_dict())

        expected = preprocessor.transform(self.training_rows)
        actual = restored.transform(self.training_rows)
        pd.testing.assert_frame_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
