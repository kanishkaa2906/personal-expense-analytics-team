"""Create a small, fully synthetic transaction file for public demos."""

from datetime import date, datetime, time, timedelta
from pathlib import Path
import random

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "transactions_synthetic_sample.csv"


def make_synthetic_transactions() -> pd.DataFrame:
    """Return deterministic fictional records matching the source schema."""
    rng = random.Random(2026)
    daily_categories = [
        ("Food", "Groceries"),
        ("Transportation", "Bus or metro"),
        ("Household", "Supplies"),
        ("Health", "Pharmacy"),
        ("Entertainment", "Streaming"),
        ("Utilities", "Electricity"),
        ("Education", "Books"),
    ]
    records: list[dict[str, object]] = []

    for index in range(96):
        transaction_day = date(2024, 1, 1) + timedelta(days=index * 3)
        mode = ["Cash", "UPI", "Debit Card"][index % 3]

        if index % 9 == 0:
            category = "Salary" if index % 2 == 0 else "Interest"
            subcategory = "Monthly pay" if category == "Salary" else "Savings"
            transaction_type = "Income"
            amount = 32000.0 if category == "Salary" else 125.0
        elif index % 13 == 0:
            category, subcategory = "Money transfer", "Own account"
            transaction_type = "Transfer-Out"
            amount = float(rng.choice([500.0, 1000.0, 2500.0]))
        else:
            transaction_type = "Expense"
            if index % 29 == 0:
                category, subcategory = "Public Provident Fund", "Monthly deposit"
                amount = 1500.0
            elif index % 23 == 0:
                category, subcategory = "Investment", "Monthly contribution"
                amount = 2000.0
            elif index % 19 == 0:
                category, subcategory = "Money transfer", "Family transfer"
                amount = 800.0
            elif index % 31 == 0:
                category, subcategory = "Transportation", "Occasional travel"
                amount = 12000.0
            else:
                category, subcategory = daily_categories[index % len(daily_categories)]
                amount = float(rng.randint(40, 1800))

        occurred_at = datetime.combine(
            transaction_day, time(hour=9 + index % 10, minute=(index * 7) % 60)
        )
        date_value = (
            transaction_day.strftime("%d/%m/%Y")
            if index % 2 == 0
            else occurred_at.strftime("%d/%m/%Y %H:%M:%S")
        )
        note = "" if index % 8 == 0 else f"Synthetic sample transaction {index + 1:03d}"
        if index % 11 == 0:
            subcategory = ""

        records.append(
            {
                "Date": date_value,
                "Mode": mode,
                "Category": category,
                "Subcategory": subcategory,
                "Note": note,
                "Amount": amount,
                "Income/Expense": transaction_type,
                "Currency": "INR",
            }
        )

    records.append(records[5].copy())  # One exact repeat to demonstrate duplicate review.
    return pd.DataFrame(records)


def main() -> None:
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample = make_synthetic_transactions()
    sample.to_csv(SAMPLE_PATH, index=False)
    print(f"Created {len(sample):,} fictional records at {SAMPLE_PATH.relative_to(PROJECT_ROOT)}")
    print("All records are synthetic and do not describe a real person.")


if __name__ == "__main__":
    main()
