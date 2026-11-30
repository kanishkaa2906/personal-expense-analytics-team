"""Clean the raw transaction data and save reviewable outputs."""

from pathlib import Path
import argparse

import pandas as pd

if __package__:
    from .load_data import load_raw_data
else:
    # This also lets beginners run this file directly from the project folder.
    from load_data import load_raw_data


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

COLUMN_RENAME = {
    "Date": "transaction_date",
    "Mode": "payment_mode",
    "Category": "category",
    "Subcategory": "subcategory",
    "Note": "note",
    "Amount": "amount",
    "Income/Expense": "transaction_type",
    "Currency": "currency",
}

TEXT_COLUMNS = [
    "payment_mode",
    "category",
    "subcategory",
    "note",
    "transaction_type",
    "currency",
]
ALLOWED_TRANSACTION_TYPES = {"Expense", "Income", "Transfer-Out"}


def clean_transactions(raw_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Return cleaned data, duplicate rows for review, and the removed-copy count."""
    data = raw_data.rename(columns=COLUMN_RENAME).copy()

    # Trim accidental spaces but preserve the original category wording and case.
    for column in TEXT_COLUMNS:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)

    # The source uses day/month/year and mixes dates with date-time values.
    data["transaction_date"] = pd.to_datetime(
        data["transaction_date"],
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")

    invalid_date_count = int(data["transaction_date"].isna().sum())
    invalid_amount_count = int((data["amount"].isna() | (data["amount"] <= 0)).sum())
    invalid_type_count = int(
        (~data["transaction_type"].isin(ALLOWED_TRANSACTION_TYPES)).sum()
    )
    if invalid_date_count or invalid_amount_count or invalid_type_count:
        raise ValueError(
            "Validation stopped the cleaning step. "
            f"Invalid dates: {invalid_date_count}; "
            f"missing or non-positive amounts: {invalid_amount_count}; "
            f"unexpected transaction types: {invalid_type_count}. "
            "Review the raw CSV before continuing."
        )

    # Keep every row in a separate review file, then remove repeated copies
    # from the analysis-ready dataset so identical transactions are not double-counted.
    duplicate_rows = data.loc[data.duplicated(keep=False)].copy()
    removed_copy_count = int(data.duplicated(keep="first").sum())
    cleaned_data = data.drop_duplicates(keep="first").copy()
    cleaned_data = cleaned_data.sort_values("transaction_date").reset_index(drop=True)

    return cleaned_data, duplicate_rows, removed_copy_count


def main(input_path: Path | None = None) -> None:
    """Load, clean, validate, and write local processed data files."""
    raw_data = load_raw_data(input_path) if input_path else load_raw_data()
    cleaned_data, duplicate_rows, removed_copy_count = clean_transactions(raw_data)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean_path = PROCESSED_DATA_DIR / "transactions_clean.csv"
    duplicate_path = PROCESSED_DATA_DIR / "duplicate_rows_for_review.csv"

    cleaned_data.to_csv(clean_path, index=False)
    duplicate_rows.to_csv(duplicate_path, index=False)

    print(f"Raw rows: {len(raw_data):,}")
    print(f"Repeated copies removed: {removed_copy_count:,}")
    print(f"Clean rows: {len(cleaned_data):,}")
    print(f"Duplicate rows saved for review: {len(duplicate_rows):,}")
    print(f"Missing subcategories preserved: {cleaned_data['subcategory'].isna().sum():,}")
    print(f"Missing notes preserved: {cleaned_data['note'].isna().sum():,}")
    print(f"Clean data saved to: {clean_path.relative_to(PROJECT_ROOT)}")
    print(f"Duplicate review saved to: {duplicate_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="CSV path (defaults to data/raw/Daily Household Transactions.csv)",
    )
    main(parser.parse_args().input)
