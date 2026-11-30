# Streamlit dashboard

The local dashboard is `app.py`. It reads the cleaned transaction file from
`data/processed/transactions_clean.csv` and, when available, the anomaly scores
from `data/processed/expense_anomaly_scores.csv`. These generated files stay
local and are ignored by Git because the source dataset's redistribution terms
are unclear.

## Run the dashboard

From the project folder in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit opens the dashboard in a browser. Use the date range and category
filters in the sidebar to update the metrics, charts, and transaction tables.
Stop the local server with `Ctrl+C` in the PowerShell window.

The transaction groups follow `docs/eda_decisions.md`: day-to-day expenses,
income, and transfers or investments are shown separately. The anomaly section
is for manual review only; the model has no verified anomaly labels and does not
confirm fraud or mistakes.
