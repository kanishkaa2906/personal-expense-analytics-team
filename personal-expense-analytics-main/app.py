"""Local Streamlit dashboard for the Personal Expense Analytics capstone."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from expense_analytics.features import add_analysis_group  # noqa: E402

CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_clean.csv"
ANOMALY_PATH = PROJECT_ROOT / "data" / "processed" / "expense_anomaly_scores.csv"

st.set_page_config(page_title="Personal Expense Analytics", page_icon="💸", layout="wide")


@st.cache_data
def load_transactions(path: Path) -> pd.DataFrame:
    """Load cleaned transactions and apply the documented analysis grouping."""
    data = pd.read_csv(path)
    required = {"transaction_date", "amount", "category", "transaction_type", "payment_mode"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Cleaned data is missing columns: {', '.join(sorted(missing))}")
    data["transaction_date"] = pd.to_datetime(data["transaction_date"], format="mixed", errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data = data.dropna(subset=["transaction_date", "amount"])
    return add_analysis_group(data)


@st.cache_data
def load_anomaly_scores(path: Path) -> pd.DataFrame:
    """Load optional model review results, if the local artifact exists."""
    if not path.exists():
        return pd.DataFrame()
    scores = pd.read_csv(path)
    if "transaction_date" in scores:
        scores["transaction_date"] = pd.to_datetime(scores["transaction_date"], format="mixed", errors="coerce")
    return scores


st.title("💸 Personal Expense Analytics")
st.caption(
    "Explore cleaned transactions, compare spending over time, and review model-flagged records. "
    "All amounts are shown in the dataset currency (INR)."
)

if not CLEAN_DATA_PATH.exists():
    st.error("Cleaned transactions were not found.")
    st.info(
        "Place the source CSV in data/raw, then run the cleaning step described in README.md."
    )
    st.stop()

try:
    transactions = load_transactions(CLEAN_DATA_PATH)
except (ValueError, OSError) as error:
    st.error(f"Could not load cleaned transactions: {error}")
    st.stop()

min_date = transactions["transaction_date"].min().date()
max_date = transactions["transaction_date"].max().date()
with st.sidebar:
    st.header("Dashboard filters")
    selected_dates = st.date_input(
        "Transaction date range", value=(min_date, max_date),
        min_value=min_date, max_value=max_date,
    )
    categories = sorted(transactions["category"].dropna().astype(str).unique())
    all_categories_label = "All categories"
    selected_category = st.selectbox(
        "Category", options=[all_categories_label, *categories]
    )

if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
else:
    start_date = end_date = selected_dates

filtered = transactions.loc[
    transactions["transaction_date"].dt.date.between(start_date, end_date)
].copy()
if selected_category != all_categories_label:
    filtered = filtered.loc[filtered["category"].astype(str).eq(selected_category)]
expenses = filtered.loc[filtered["analysis_group"].eq("Expense")]
income = filtered.loc[filtered["analysis_group"].eq("Income")]
transfers = filtered.loc[filtered["analysis_group"].eq("Transfer/Investment")]

expense_total = float(expenses["amount"].sum())
income_total = float(income["amount"].sum())
transfer_total = float(transfers["amount"].sum())
with st.container(horizontal=True):
    st.metric("Day-to-day expenses", f"₹{expense_total:,.2f}", border=True)
    st.metric("Income", f"₹{income_total:,.2f}", border=True)
    st.metric("Transfers / investments", f"₹{transfer_total:,.2f}", border=True)
    st.metric(
        "Income less all outflows",
        f"₹{income_total - expense_total - transfer_total:,.2f}",
        border=True,
    )
    st.metric("Transactions", f"{len(filtered):,}", border=True)

if filtered.empty:
    st.warning("No transactions match the selected filters.")
    st.stop()

st.subheader("Monthly cash flow")
monthly = filtered.assign(
    month=filtered["transaction_date"].dt.to_period("M").dt.to_timestamp()
).pivot_table(index="month", columns="analysis_group", values="amount", aggfunc="sum", fill_value=0).sort_index()
chart_columns = [name for name in ["Expense", "Income", "Transfer/Investment"] if name in monthly]
st.line_chart(monthly[chart_columns], y_label="Amount (INR)", alt="Monthly income, day-to-day expenses, and transfers or investments")

left_chart, right_chart = st.columns(2)
with left_chart:
    st.subheader("Day-to-day expenses by category")
    if expenses.empty:
        st.info("No day-to-day expenses match these filters.")
    else:
        by_category = expenses.groupby("category")["amount"].sum().sort_values(ascending=False).head(12)
        st.bar_chart(
            by_category,
            horizontal=True,
            x_label="Amount (INR)",
            alt="Day-to-day expense totals for the top categories",
        )
with right_chart:
    st.subheader("Day-to-day expenses by payment mode")
    if expenses.empty:
        st.info("No day-to-day expenses match these filters.")
    else:
        by_mode = expenses.groupby("payment_mode")["amount"].sum().sort_values(ascending=False)
        st.bar_chart(
            by_mode,
            x_label="Payment mode",
            y_label="Amount (INR)",
            alt="Day-to-day expense totals by payment mode",
        )

st.subheader("Transactions to review")
st.caption(
    "Model flags are review suggestions, not confirmed fraud or errors. "
    "The model has no verified anomaly labels."
)
scores = load_anomaly_scores(ANOMALY_PATH)
if scores.empty or "is_anomaly" not in scores:
    st.info("No anomaly score file found. Run the anomaly analysis to populate this table.")
else:
    flagged = scores.loc[scores["is_anomaly"].astype(bool)].copy()
    if "transaction_date" in flagged:
        flagged = flagged.loc[flagged["transaction_date"].dt.date.between(start_date, end_date)]
    if "category" in flagged:
        if selected_category != all_categories_label:
            flagged = flagged.loc[flagged["category"].astype(str).eq(selected_category)]
    display_columns = [
        col for col in ["transaction_date", "amount", "category", "subcategory", "payment_mode", "anomaly_score"]
        if col in flagged.columns
    ]
    flagged = flagged.sort_values("anomaly_score", ascending=False)
    st.write(f"{len(flagged):,} flagged transaction(s) match the current filters.")
    st.dataframe(
        flagged[display_columns],
        width="stretch",
        hide_index=True,
        alt="Transactions flagged by the anomaly model for manual review",
    )

with st.expander("View filtered transactions"):
    st.dataframe(
        filtered.sort_values("transaction_date", ascending=False),
        width="stretch",
        hide_index=True,
        alt="All transactions matching the selected date and category filters",
    )

st.caption("Built for the Personal Expense Analytics capstone · Data stays local.")
