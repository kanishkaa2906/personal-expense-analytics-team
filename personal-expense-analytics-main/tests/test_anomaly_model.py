"""Checks that the pure-Python forest can be exported and restored."""

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from expense_analytics.anomaly_model import PurePythonIsolationForest


class IsolationForestExportTests(unittest.TestCase):
    def test_restored_model_keeps_scores_and_predictions(self) -> None:
        sample_matrix = pd.DataFrame(
            {
                "log_amount": [1.0, 1.2, 1.4, 1.8, 2.0, 2.2, 2.4, 2.8],
                "month_sin": [0.0, 0.5, 0.9, 1.0, 0.9, 0.5, 0.0, -0.5],
                "month_cos": [1.0, 0.8, 0.4, 0.0, -0.4, -0.8, -1.0, -0.8],
                "is_weekend": [0, 0, 1, 0, 1, 0, 1, 0],
            }
        )
        model = PurePythonIsolationForest(
            n_estimators=8,
            max_samples=8,
            contamination=0.25,
            random_state=7,
        ).fit(sample_matrix)

        exported_json = json.dumps(model.to_dict())
        restored_model = PurePythonIsolationForest.from_dict(json.loads(exported_json))

        self.assertEqual(restored_model.score_samples(sample_matrix), model.score_samples(sample_matrix))
        self.assertEqual(restored_model.predict(sample_matrix), model.predict(sample_matrix))


if __name__ == "__main__":
    unittest.main()
