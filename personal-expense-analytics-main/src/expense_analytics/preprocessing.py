"""Reusable pandas preprocessing for the expense anomaly-detection workflow."""

from pathlib import Path

import pandas as pd

if __package__:
    from .features import CATEGORICAL_FEATURE_COLUMNS, MODEL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS
else:
    from features import CATEGORICAL_FEATURE_COLUMNS, MODEL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "expense_model_features.csv"
PREPROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "expense_preprocessed.csv"
UNKNOWN_LABEL = "Unknown"


class ExpensePreprocessor:
    """Learn imputing values and category vocabularies, then reuse them later."""

    def __init__(self) -> None:
        self.numeric_medians: dict[str, float] = {}
        self.category_values: dict[str, list[str]] = {}
        self.output_columns: list[str] = []
        self.is_fitted = False

    @staticmethod
    def _clean_category_values(values: pd.Series) -> pd.Series:
        """Trim category text and replace blanks with one explicit value."""
        cleaned = values.astype("string").str.strip().replace("", pd.NA)
        return cleaned.fillna(UNKNOWN_LABEL)

    def _check_columns(self, features: pd.DataFrame) -> None:
        missing_columns = set(MODEL_FEATURE_COLUMNS).difference(features.columns)
        if missing_columns:
            missing_list = ", ".join(sorted(missing_columns))
            raise ValueError(f"Input is missing model features: {missing_list}")

    def fit(self, features: pd.DataFrame) -> "ExpensePreprocessor":
        """Learn medians and category values from training rows only."""
        self._check_columns(features)
        self.numeric_medians = {}
        self.category_values = {}

        for column in NUMERIC_FEATURE_COLUMNS:
            numeric_values = pd.to_numeric(features[column], errors="coerce")
            median = numeric_values.median()
            if pd.isna(median):
                raise ValueError(f"Cannot learn a median because '{column}' has no numeric values.")
            self.numeric_medians[column] = float(median)

        for column in CATEGORICAL_FEATURE_COLUMNS:
            cleaned_values = self._clean_category_values(features[column])
            values = sorted(set(cleaned_values.tolist()) | {UNKNOWN_LABEL})
            self.category_values[column] = values

        self.output_columns = list(NUMERIC_FEATURE_COLUMNS)
        for column in CATEGORICAL_FEATURE_COLUMNS:
            self.output_columns.extend(
                f"{column}__{category}" for category in self.category_values[column]
            )

        self.is_fitted = True
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Apply the learned imputations and one-hot encoding to new rows."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() or fit_transform() before transform().")
        self._check_columns(features)

        encoded_columns: dict[str, pd.Series] = {}
        for column in NUMERIC_FEATURE_COLUMNS:
            numeric_values = pd.to_numeric(features[column], errors="coerce")
            encoded_columns[column] = numeric_values.fillna(self.numeric_medians[column]).astype(float)

        for column in CATEGORICAL_FEATURE_COLUMNS:
            cleaned_values = self._clean_category_values(features[column])
            known_values = set(self.category_values[column])
            cleaned_values = cleaned_values.where(cleaned_values.isin(known_values), UNKNOWN_LABEL)
            for category in self.category_values[column]:
                encoded_name = f"{column}__{category}"
                encoded_columns[encoded_name] = cleaned_values.eq(category).astype("int8")

        return pd.DataFrame(encoded_columns, index=features.index)[self.output_columns]

    def fit_transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Learn the preprocessing rules and encode the same rows."""
        return self.fit(features).transform(features)

    def to_dict(self) -> dict[str, object]:
        """Export learned preprocessing state in a JSON-friendly form."""
        if not self.is_fitted:
            raise RuntimeError("Fit the preprocessor before exporting its state.")
        return {
            "numeric_medians": self.numeric_medians,
            "category_values": self.category_values,
            "output_columns": self.output_columns,
            "unknown_label": UNKNOWN_LABEL,
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "ExpensePreprocessor":
        """Restore learned medians and category vocabularies from exported state."""
        preprocessor = cls()
        preprocessor.numeric_medians = {
            str(column): float(value)
            for column, value in dict(state["numeric_medians"]).items()
        }
        preprocessor.category_values = {
            str(column): [str(value) for value in values]
            for column, values in dict(state["category_values"]).items()
        }
        preprocessor.output_columns = [str(value) for value in state["output_columns"]]
        preprocessor.is_fitted = True
        return preprocessor


def main() -> None:
    """Fit the reusable preprocessor and save a local encoded feature matrix."""
    if not FEATURE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {FEATURE_DATA_PATH}. Run features.py first."
        )

    feature_data = pd.read_csv(FEATURE_DATA_PATH)
    model_features = feature_data[MODEL_FEATURE_COLUMNS]
    preprocessor = ExpensePreprocessor()
    encoded_data = preprocessor.fit_transform(model_features)
    encoded_data.to_csv(PREPROCESSED_DATA_PATH, index=False)

    print(f"Rows prepared: {len(encoded_data):,}")
    print(f"Input model features: {len(MODEL_FEATURE_COLUMNS)}")
    print(f"Encoded numeric and one-hot columns: {encoded_data.shape[1]}")
    print("Missing category values mapped to 'Unknown':")
    for column in CATEGORICAL_FEATURE_COLUMNS:
        missing_count = int(model_features[column].isna().sum())
        print(f"  {column}: {missing_count:,}")
    print(f"\nEncoded data saved to: {PREPROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)}")
    print("The encoded matrix is local and ignored by Git.")


if __name__ == "__main__":
    main()
