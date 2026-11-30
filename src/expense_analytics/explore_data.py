"""Create first-look charts and summaries from the cleaned transactions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save chart files without opening a separate window.

import matplotlib.pyplot as plt
import pandas as pd

if __package__:
    from .features import add_analysis_group
else:
    from features import add_analysis_group


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_clean.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


def load_clean_data(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned CSV and make sure its key analysis fields are usable."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find the cleaned data file at: {path}\n"
            "Run clean_data.py first to create it."
        )

    data = pd.read_csv(path)
    required_columns = {"transaction_date", "amount", "category", "transaction_type"}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"The cleaned CSV is missing required columns: {missing_list}")

    data["transaction_date"] = pd.to_datetime(
        data["transaction_date"], format="mixed", errors="coerce"
    )
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    if data["transaction_date"].isna().any() or data["amount"].isna().any():
        raise ValueError("Cleaned data contains an invalid date or amount.")

    return data


def make_exploration_outputs(data: pd.DataFrame) -> dict[str, object]:
    """Save charts and summary tables, returning headline results."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    data = add_analysis_group(data)
    inferred_transfer_mask = (
        data["transaction_type"].eq("Expense")
        & data["analysis_group"].eq("Transfer/Investment")
    )

    expenses = data.loc[data["analysis_group"] == "Expense"].copy()
    incomes = data.loc[data["analysis_group"] == "Income"].copy()
    transfers = data.loc[data["analysis_group"] == "Transfer/Investment"].copy()
    if expenses.empty:
        raise ValueError("No Expense transactions were found in the cleaned data.")

    category_totals = (
        expenses.groupby("category", dropna=False)["amount"]
        .sum()
        .sort_values(ascending=False)
    )
    top_categories = category_totals.head(10).sort_values()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_categories.index.astype(str), top_categories.values, color="#2878B5")
    ax.set_title("Top 10 expense categories")
    ax.set_xlabel("Total amount (INR)")
    ax.set_ylabel("Category")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "top_expense_categories.png", dpi=160)
    plt.close(fig)

    # Transfers and likely investments are excluded from day-to-day spending trends.
    spending_and_income = data.loc[
        data["analysis_group"].isin(["Expense", "Income"])
    ].copy()
    spending_and_income["month"] = spending_and_income["transaction_date"].dt.to_period("M")
    monthly_totals = spending_and_income.pivot_table(
        index="month",
        columns="analysis_group",
        values="amount",
        aggfunc="sum",
        fill_value=0,
    )
    all_months = pd.period_range(monthly_totals.index.min(), monthly_totals.index.max(), freq="M")
    monthly_totals = monthly_totals.reindex(all_months, fill_value=0)
    monthly_totals.index = monthly_totals.index.astype(str)
    for column in ("Expense", "Income"):
        if column not in monthly_totals:
            monthly_totals[column] = 0.0

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(monthly_totals.index, monthly_totals["Expense"], label="Expenses", color="#C44E52")
    ax.plot(monthly_totals.index, monthly_totals["Income"], label="Income", color="#55A868")
    tick_positions = list(range(0, len(monthly_totals.index), 3))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(monthly_totals.index[tick_positions], rotation=45, ha="right")
    ax.set_title("Monthly income and expenses")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total amount (INR)")
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "monthly_income_and_expenses.png", dpi=160)
    plt.close(fig)

    transaction_counts = data["analysis_group"].value_counts().reindex(
        ["Expense", "Income", "Transfer/Investment"], fill_value=0
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(transaction_counts.index, transaction_counts.values, color=["#C44E52", "#55A868", "#8172B2"])
    ax.set_title("Record count by analysis group")
    ax.set_xlabel("Number of records")
    ax.set_ylabel("Analysis group")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "transaction_counts_by_type.png", dpi=160)
    plt.close(fig)

    category_totals.rename("total_amount").to_csv(reports_dir / "eda_category_totals.csv")
    monthly_totals.to_csv(reports_dir / "eda_monthly_totals.csv", index_label="month")

    top_category = str(category_totals.index[0])
    top_category_amount = float(category_totals.iloc[0])
    top_month = str(monthly_totals["Expense"].idxmax())
    headline_results: dict[str, object] = {
        "rows_analyzed": int(len(data)),
        "day_to_day_expense_total_inr": float(expenses["amount"].sum()),
        "income_total_inr": float(incomes["amount"].sum()),
        "source_transfer_out_total_inr": float(
            data.loc[data["transaction_type"] == "Transfer-Out", "amount"].sum()
        ),
        "expense_rows_reclassified_by_category": int(inferred_transfer_mask.sum()),
        "expense_amount_reclassified_by_category_inr": float(
            data.loc[inferred_transfer_mask, "amount"].sum()
        ),
        "transfer_and_investment_total_inr": float(transfers["amount"].sum()),
        "top_expense_category": top_category,
        "top_expense_category_total_inr": top_category_amount,
        "highest_expense_month": top_month,
    }
    summary_text = "\n".join(f"{key}: {value}" for key, value in headline_results.items())
    (reports_dir / "eda_summary.txt").write_text(summary_text + "\n", encoding="utf-8")

    return headline_results


def main() -> None:
    """Run the first exploratory analysis and print its headline results."""
    data = load_clean_data()
    results = make_exploration_outputs(data)
    print(f"Analyzed {results['rows_analyzed']:,} cleaned rows.")
    print(f"Day-to-day expenses (INR): {results['day_to_day_expense_total_inr']:,.2f}")
    print(f"Total income (INR): {results['income_total_inr']:,.2f}")
    print(
        "Source Transfer-Out total (INR): "
        f"{results['source_transfer_out_total_inr']:,.2f}"
    )
    print(
        "Rows labeled Expense but grouped as potential transfers/investments: "
        f"{results['expense_rows_reclassified_by_category']:,} "
        f"({results['expense_amount_reclassified_by_category_inr']:,.2f} INR)"
    )
    print(
        "Combined transfer/investment total (INR): "
        f"{results['transfer_and_investment_total_inr']:,.2f}"
    )
    print(
        "Largest expense category: "
        f"{results['top_expense_category']} ({results['top_expense_category_total_inr']:,.2f} INR)"
    )
    print(f"Highest-expense month: {results['highest_expense_month']}")
    print(f"Charts saved in: {FIGURES_DIR.relative_to(PROJECT_ROOT)}")
    print("EDA summary tables and headline results saved in the reports folder.")


if __name__ == "__main__":
    main()
