"""Load and profile the capstone's locally stored raw transaction CSV."""

from pathlib import Path
import argparse

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Daily Household Transactions.csv"

REQUIRED_COLUMNS = {
    "Date",
    "Mode",
    "Category",
    "Subcategory",
    "Note",
    "Amount",
    "Income/Expense",
    "Currency",
}


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and check that all expected fields are present."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find the raw data file at: {path}\n"
            "Place 'Daily Household Transactions.csv' in the data/raw folder."
        )

    data = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"The CSV is missing required columns: {missing_list}")

    return data


def main(input_path: Path = RAW_DATA_PATH) -> None:
    """Print a first look at the loaded data without changing the source file."""
    data = load_raw_data(input_path)

    print(f"Loaded {len(data):,} rows and {len(data.columns)} columns.")
    print("\nColumns:")
    print(", ".join(data.columns))

    print("\nMissing values by column:")
    print(data.isna().sum().to_string())

    duplicate_count = int(data.duplicated().sum())
    print(f"\nExact duplicate rows: {duplicate_count:,}")

    print("\nTransaction types:")
    print(data["Income/Expense"].value_counts(dropna=False).to_string())

    print("\nFirst five rows:")
    print(data.head().to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATA_PATH,
        help="CSV path (defaults to data/raw/Daily Household Transactions.csv)",
    )
    main(parser.parse_args().input)
