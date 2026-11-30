# Personal Expense Analytics

A beginner-friendly data-engineering and analytics capstone. The workflow profiles and validates transaction data, removes duplicate copies, documents spending assumptions, creates reusable model features, records anomaly-detection experiments, and presents the results in a local Streamlit dashboard.

## Problem

Personal transaction exports often contain mixed date formats, missing descriptive fields, duplicate records, and transfers that can be mistaken for day-to-day spending. This project builds a repeatable pipeline that keeps the source labels available for audit while producing analysis-ready outputs and reviewable insights.

The included Kaggle dataset is described as dummy transactions for one individual. Treat the results as a demonstration of the workflow, not as evidence about a real household.

## Current features

- Raw-file schema checks and a non-destructive data profile.
- Cleaning, validation, duplicate review outputs, and documented missing-value decisions.
- Exploratory analysis with saved charts and summary tables.
- Calendar, amount, and category feature engineering.
- Reusable preprocessing with median imputation, an `Unknown` category, and one-hot encoding.
- A pure-Python Isolation Forest with repeatable contamination-sensitivity runs and JSON model export.
- A local Streamlit dashboard with date/category filters, cash-flow metrics, charts, and anomaly review suggestions.
- Unit tests using synthetic in-memory records.

## Project layout

```text
app.py                         Streamlit dashboard
data/sample/                   Fictional sample CSV (tracked by Git)
data/raw/                      Local source file (ignored by Git)
data/processed/                Generated analysis files (ignored by Git)
docs/                          Data, design, and testing decisions
models/                        Local exported model files (ignored by Git)
reports/figures/               Generated charts (ignored by Git)
src/expense_analytics/         Reusable data and modeling scripts
tests/                         Automated unit tests
```

## Setup on Windows PowerShell

Run these commands from the project folder. Activation is optional; using the virtual environment's Python directly avoids PowerShell script execution-policy issues.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data setup and reuse

The repository includes a small synthetic CSV that is safe to share and works with the pipeline. To use the larger [Daily Transactions Dataset on Kaggle](https://www.kaggle.com/datasets/prasad22/daily-transactions-dataset), download `Daily Household Transactions.csv` and place it here:

```text
data/raw/Daily Household Transactions.csv
```

Kaggle currently displays **“Other (specified in description)”** as the license, but the visible description does not state the additional terms. Until reuse is confirmed, do not commit or redistribute the source CSV or outputs derived from it. The `.gitignore` excludes the raw file, processed data, model artifacts, experiment log, and generated figures. The synthetic sample is fictional and contains no records from the Kaggle data. See [docs/data_source.md](docs/data_source.md) and [docs/sample_data.md](docs/sample_data.md).

## Run the pipeline

Each command is run from the project folder in PowerShell. To try the public synthetic sample, run:

```powershell
.\.venv\Scripts\python.exe src\expense_analytics\load_data.py --input data\sample\transactions_synthetic_sample.csv
.\.venv\Scripts\python.exe src\expense_analytics\clean_data.py --input data\sample\transactions_synthetic_sample.csv
.\.venv\Scripts\python.exe src\expense_analytics\explore_data.py
.\.venv\Scripts\python.exe src\expense_analytics\features.py
.\.venv\Scripts\python.exe src\expense_analytics\preprocessing.py
.\.venv\Scripts\python.exe src\expense_analytics\anomaly_model.py
```

Run them in order. The first two commands accept any CSV path using the expected eight columns; without `--input`, they use the Kaggle file in `data/raw`. Cleaning creates `data/processed/transactions_clean.csv`; later steps use that file. Running the sample workflow overwrites local processed outputs from any prior run. The anomaly step writes a local score file, experiment log, and JSON model artifact. Those outputs are intentionally ignored by Git while the source reuse terms remain unresolved.

## Run the dashboard

After cleaning and anomaly scoring, start the local dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local address, usually `http://localhost:8501`. Stop the server with **Ctrl+C** in the PowerShell window running it. More detail is in [docs/dashboard.md](docs/dashboard.md).

## Run checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use small synthetic records and do not need the Kaggle CSV or a trained model artifact. Details are in [docs/testing.md](docs/testing.md).

## Interpretation and limitations

- The source data uses `Expense`, `Income`, and `Transfer-Out` labels. Category names such as `Investment` and `Money transfer` are treated as transfer/investment activity for analysis; this is a documented assumption, not verified transaction intent.
- The anomaly model uses amount and calendar features. It has no verified anomaly labels, so flags are candidates for manual review, not confirmed fraud or errors.
- The dataset is described as dummy data, has limited coverage through 2018, and may not represent broader spending behavior.
- Generated artifacts remain local until data redistribution rights are clear. The public synthetic sample is available for a reproducible demo; the final capstone report remains to be added.

## Design notes

- [Data source and reuse status](docs/data_source.md)
- [Cleaning decisions](docs/cleaning_decisions.md)
- [EDA decisions](docs/eda_decisions.md)
- [Feature engineering](docs/feature_engineering.md)
- [Reusable preprocessing](docs/preprocessing_pipeline.md)
- [Anomaly model and experiments](docs/anomaly_model.md)
- [Dashboard](docs/dashboard.md)
- [Testing](docs/testing.md)
