# Pure-Python anomaly detection

## Model

The project uses a small Isolation Forest implementation written with Python's standard library. It fits random isolation trees to four numeric features: `log_amount`, `month_sin`, `month_cos`, and `is_weekend`. Category and payment method remain beside each result for human review, but do not affect the score. Records that receive shorter average paths get higher anomaly scores. A higher score means “more unusual relative to this dataset.”

Default run settings are 50 trees, a maximum tree sample of 256 rows, random seed 42, and 5% contamination. The script also records 2% and 10% contamination runs to show how the assumed flag rate changes the results.

The initial flat-column run flagged Credit Card transactions disproportionately: 54% of its flags used a credit card even though only 8.1% of analyzed rows did. Balancing splits across source fields did not fix the skew; it raised the Credit Card share of flags to 62%. The current version therefore scores only amount and calendar features. This keeps rare category and payment labels from driving anomaly flags. The experiment log records the model input feature list so runs can be compared.

## Experiment tracking and outputs

- `reports/experiment_runs.csv` stores the parameter and score summary for each run.
- `data/processed/expense_anomaly_scores.csv` stores scores and review flags beside transaction metadata.
- `models/expense_isolation_forest.json` stores the tree splits and fitted preprocessing state.

These outputs remain local because the dataset's public reuse terms are unclear. The source data contains no verified anomaly labels, so accuracy, precision, and recall are not reported. Review flagged rows for plausibility and describe them as candidates, not confirmed fraud or errors.

## Environment note

Windows Application Control blocked SciPy's compiled `_flapack` library in this environment. This implementation avoids scikit-learn and SciPy; it does not require changing or bypassing the system policy.
