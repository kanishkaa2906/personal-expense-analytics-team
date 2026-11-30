# Synthetic sample data

`data/sample/transactions_synthetic_sample.csv` contains fictional expense, income, and transfer records with the same eight column names expected by the source-data loader. It is generated locally from deterministic rules in `src/expense_analytics/create_sample_data.py` and does not contain rows copied or transformed from the Kaggle dataset.

The sample intentionally includes mixed date precision, blank notes and subcategories, a few investment-like expense categories, and one exact duplicate. This gives the cleaning and analysis workflow realistic data-quality cases without exposing personal financial records or redistributing third-party data.

Regenerate it with:

```powershell
.\.venv\Scripts\python.exe src\expense_analytics\create_sample_data.py
```

The sample CSV is committed for reproducible public demos. Outputs created by the pipeline remain ignored by Git.
