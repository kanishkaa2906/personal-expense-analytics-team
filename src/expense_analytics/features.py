"""Create reusable analysis groups and features for unusual-expense detection."""

import math
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_clean.csv"
FEATURES_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "expense_model_features.csv"

TRANSFER_LIKE_CATEGORIES = {
    "money transfer",
    "investment",
    "public provident fund",
    "recurring deposit",
}

NUMERIC_FEATURE_COLUMNS = [
    "log_amount",
    "month_sin",
    "month_cos",
    "is_weekend",
]
CATEGORICAL_FEATURE_COLUMNS = [
    "day_of_week",
    "category",
    "subcategory",
    "payment_mode",
]
MODEL_FEATURE_COLUMNS = [*NUMERIC_FEATURE_COLUMNS, *CATEGORICAL_FEATURE_COLUMNS]


def add_analysis_group(data: pd.DataFrame) -> pd.DataFrame:
    """Separate day-to-day expenses from source-labeled and inferred transfers."""
    grouped_data = data.copy()
    grouped_data["analysis_group"] = grouped_data["transaction_type"].replace(
        {"Transfer-Out": "Transfer/Investment"}
    )
    normalized_category = (
        grouped_data["category"].astype("string").str.strip().str.casefold()
    )
    inferred_transfer_mask = (
        grouped_data["transaction_type"].eq("Expense")
        & normalized_category.isin(TRANSFER_LIKE_CATEGORIES)
    )
    grouped_data.loc[inferred_transfer_mask, "analysis_group"] = "Transfer/Investment"
    return grouped_data


def engineer_expense_features(clean_data: pd.DataFrame) -> pd.DataFrame:
    """Return traceable metadata plus model features for day-to-day expenses."""
    required_columns = {
        "transaction_date",
        "amount",
        "category",
        "subcategory",
        "payment_mode",
        "transaction_type",
    }
    missing_columns = required_columns.difference(clean_data.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"Cleaned data is missing required columns: {missing_list}")

    data = clean_data.copy().reset_index(drop=True)
    data["transaction_date"] = pd.to_datetime(
        data["transaction_date"], format="mixed", errors="coerce"
    )
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    if data["transaction_date"].isna().any():
        raise ValueError("Cannot engineer features: one or more dates are invalid.")
    if data["amount"].isna().any() or (data["amount"] <= 0).any():
        raise ValueError("Cannot engineer features: amounts must be numeric and positive.")

    data = add_analysis_group(data)
    expenses = data.loc[data["analysis_group"] == "Expense"].copy().reset_index(drop=True)
    if expenses.empty:
        raise ValueError("No day-to-day expenses were found for feature engineering.")

    # The generated ID is metadata for matching later model flags to these rows.
    features = expenses[
        ["transaction_date", "amount", "category", "subcategory", "payment_mode"]
    ].copy()
    features.insert(0, "transaction_id", range(1, len(features) + 1))

    month_number = features["transaction_date"].dt.month
    month_angle = 2 * math.pi * (month_number - 1) / 12
    weekday_number = features["transaction_date"].dt.day_of_week

    features["log_amount"] = features["amount"].map(math.log1p)
    features["month_sin"] = month_angle.map(math.sin)
    features["month_cos"] = month_angle.map(math.cos)
    features["is_weekend"] = weekday_number.ge(5).astype("int8")
    features["day_of_week"] = features["transaction_date"].dt.day_name()

    return features[
        [
            "transaction_id",
            "transaction_date",
            "amount",
            *MODEL_FEATURE_COLUMNS,
        ]
    ]


def main() -> None:
    """Build and save the feature table used by the later ML pipeline."""
    if not CLEAN_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {CLEAN_DATA_PATH}. Run clean_data.py first."
        )

    clean_data = pd.read_csv(CLEAN_DATA_PATH)
    features = engineer_expense_features(clean_data)
    features.to_csv(FEATURES_OUTPUT_PATH, index=False)

    print(f"Day-to-day expense rows prepared: {len(features):,}")
    print(f"Model input features: {', '.join(MODEL_FEATURE_COLUMNS)}")
    print("Missing values by model feature:")
    print(features[MODEL_FEATURE_COLUMNS].isna().sum().to_string())
    print("\nFirst five prepared records:")
    print(features.head().to_string(index=False))
    print(f"\nFeature data saved to: {FEATURES_OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
