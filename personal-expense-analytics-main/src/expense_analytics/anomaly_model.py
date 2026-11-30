"""A small Isolation Forest implementation using Python's standard library."""

from __future__ import annotations

import json
import math
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if __package__:
    from .features import MODEL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS
    from .preprocessing import ExpensePreprocessor
else:
    from features import MODEL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS
    from preprocessing import ExpensePreprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURE_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "expense_model_features.csv"
PREPROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "expense_preprocessed.csv"
MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "expense_isolation_forest.json"
SCORES_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "expense_anomaly_scores.csv"
EXPERIMENT_LOG_PATH = PROJECT_ROOT / "reports" / "experiment_runs.csv"

EULER_MASCHERONI = 0.5772156649015329


class IsolationNode:
    """One split or leaf in an isolation tree."""

    def __init__(
        self,
        size: int,
        feature_index: int | None = None,
        split_value: float | None = None,
        left: "IsolationNode | None" = None,
        right: "IsolationNode | None" = None,
    ) -> None:
        self.size = size
        self.feature_index = feature_index
        self.split_value = split_value
        self.left = left
        self.right = right

    def to_dict(self) -> dict[str, object]:
        """Represent this node as compact JSON-friendly keys."""
        if self.feature_index is None:
            return {"n": self.size}
        return {
            "n": self.size,
            "f": self.feature_index,
            "s": self.split_value,
            "l": self.left.to_dict() if self.left else None,
            "r": self.right.to_dict() if self.right else None,
        }


def average_path_length(sample_count: int) -> float:
    """Expected isolation-tree path adjustment for a leaf of this size."""
    if sample_count <= 1:
        return 0.0
    if sample_count == 2:
        return 1.0

    n_minus_one = sample_count - 1
    harmonic_approximation = (
        math.log(n_minus_one)
        + EULER_MASCHERONI
        + 1 / (2 * n_minus_one)
        - 1 / (12 * n_minus_one**2)
    )
    return 2 * harmonic_approximation - 2 * n_minus_one / sample_count


def select_top_anomalies(
    scores: list[float], contamination: float
) -> tuple[float, set[int]]:
    """Return the score threshold and the exact highest-scoring row indexes."""
    if not 0 < contamination < 0.5:
        raise ValueError("contamination must be greater than 0 and less than 0.5")
    anomaly_count = max(1, math.ceil(len(scores) * contamination))
    ranked_indexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    selected = set(ranked_indexes[:anomaly_count])
    threshold = scores[ranked_indexes[anomaly_count - 1]]
    return threshold, selected


class PurePythonIsolationForest:
    """Isolation Forest scorer that does not import SciPy or scikit-learn."""

    def __init__(
        self,
        n_estimators: int = 50,
        max_samples: int = 256,
        contamination: float = 0.05,
        random_state: int = 42,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if max_samples < 2:
            raise ValueError("max_samples must be at least 2")
        if not 0 < contamination < 0.5:
            raise ValueError("contamination must be greater than 0 and less than 0.5")

        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.feature_names: list[str] = []
        self.feature_groups: dict[str, list[int]] = {}
        self.sample_size = 0
        self.max_depth = 0
        self.trees: list[IsolationNode] = []
        self.threshold_: float | None = None
        self.training_anomaly_indexes_: set[int] = set()

    @staticmethod
    def _as_rows(matrix: pd.DataFrame) -> list[list[float]]:
        """Convert a numeric dataframe to ordinary Python lists."""
        rows = matrix.to_numpy(dtype=float).tolist()
        if not rows or not rows[0]:
            raise ValueError("The model needs at least one row and one feature.")
        if any(not math.isfinite(value) for row in rows for value in row):
            raise ValueError("The model matrix must contain only finite numbers.")
        return rows

    def _build_tree(
        self,
        rows: list[list[float]],
        row_indexes: list[int],
        depth: int,
        generator: random.Random,
    ) -> IsolationNode:
        row_count = len(row_indexes)
        if row_count <= 1 or depth >= self.max_depth:
            return IsolationNode(size=row_count)

        candidate_groups = list(self.feature_groups.items())
        generator.shuffle(candidate_groups)
        selected_feature: int | None = None
        lower_bound = 0.0
        upper_bound = 0.0
        for _, group_feature_indexes in candidate_groups:
            candidate_features = list(group_feature_indexes)
            generator.shuffle(candidate_features)
            for feature_index in candidate_features:
                values = [rows[row_index][feature_index] for row_index in row_indexes]
                low = min(values)
                high = max(values)
                if low < high:
                    selected_feature = feature_index
                    lower_bound = low
                    upper_bound = high
                    break
            if selected_feature is not None:
                break

        if selected_feature is None:
            return IsolationNode(size=row_count)

        split_value = generator.uniform(lower_bound, upper_bound)
        left_indexes = [
            row_index
            for row_index in row_indexes
            if rows[row_index][selected_feature] < split_value
        ]
        right_indexes = [
            row_index
            for row_index in row_indexes
            if rows[row_index][selected_feature] >= split_value
        ]

        # A split at the exact minimum can leave one side empty; retry at midpoint.
        if not left_indexes or not right_indexes:
            split_value = (lower_bound + upper_bound) / 2
            left_indexes = [
                row_index
                for row_index in row_indexes
                if rows[row_index][selected_feature] < split_value
            ]
            right_indexes = [
                row_index
                for row_index in row_indexes
                if rows[row_index][selected_feature] >= split_value
            ]
        if not left_indexes or not right_indexes:
            return IsolationNode(size=row_count)

        return IsolationNode(
            size=row_count,
            feature_index=selected_feature,
            split_value=split_value,
            left=self._build_tree(rows, left_indexes, depth + 1, generator),
            right=self._build_tree(rows, right_indexes, depth + 1, generator),
        )

    @staticmethod
    def _path_length(row: list[float], node: IsolationNode, depth: int = 0) -> float:
        if node.feature_index is None:
            return depth + average_path_length(node.size)
        if row[node.feature_index] < node.split_value:
            return PurePythonIsolationForest._path_length(row, node.left, depth + 1)
        return PurePythonIsolationForest._path_length(row, node.right, depth + 1)

    def fit(self, matrix: pd.DataFrame) -> "PurePythonIsolationForest":
        """Build random isolation trees and learn a training-set score threshold."""
        rows = self._as_rows(matrix)
        self.feature_names = [str(column) for column in matrix.columns]
        numeric_features = set(NUMERIC_FEATURE_COLUMNS)
        self.feature_groups = {}
        for feature_index, feature_name in enumerate(self.feature_names):
            if feature_name in numeric_features:
                group_name = feature_name
            else:
                group_name = feature_name.split("__", maxsplit=1)[0]
            self.feature_groups.setdefault(group_name, []).append(feature_index)
        self.sample_size = min(self.max_samples, len(rows))
        self.max_depth = math.ceil(math.log2(self.sample_size))
        generator = random.Random(self.random_state)
        self.trees = []

        for _ in range(self.n_estimators):
            sample_indexes = generator.sample(range(len(rows)), self.sample_size)
            self.trees.append(self._build_tree(rows, sample_indexes, 0, generator))

        training_scores = self.score_samples(matrix)
        self.threshold_, self.training_anomaly_indexes_ = select_top_anomalies(
            training_scores, self.contamination
        )
        return self

    def score_samples(self, matrix: pd.DataFrame) -> list[float]:
        """Return anomaly scores, where higher values indicate shorter paths."""
        if not self.trees:
            raise RuntimeError("Call fit() before score_samples().")
        if list(matrix.columns) != self.feature_names:
            raise ValueError("Input columns must match the columns used during fit().")

        rows = self._as_rows(matrix)
        normalization = average_path_length(self.sample_size)
        if normalization == 0:
            return [0.5] * len(rows)

        scores = []
        for row in rows:
            average_path = sum(self._path_length(row, tree) for tree in self.trees)
            average_path /= len(self.trees)
            scores.append(2 ** (-average_path / normalization))
        return scores

    def predict(self, matrix: pd.DataFrame) -> list[int]:
        """Return 1 for an anomaly and 0 for a typical record."""
        if self.threshold_ is None:
            raise RuntimeError("Call fit() before predict().")
        scores = self.score_samples(matrix)
        return [int(score >= self.threshold_) for score in scores]

    def to_dict(self) -> dict[str, object]:
        """Export the fitted forest to a JSON-friendly structure."""
        if not self.trees or self.threshold_ is None:
            raise RuntimeError("Fit the forest before exporting its state.")
        return {
            "algorithm": "PurePythonIsolationForest",
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "sample_size": self.sample_size,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "feature_groups": self.feature_groups,
            "feature_sampling": "balanced_by_source_field",
            "max_depth": self.max_depth,
            "threshold": self.threshold_,
            "trees": [tree.to_dict() for tree in self.trees],
        }

    @staticmethod
    def _restore_node(state: dict[str, object]) -> IsolationNode:
        """Rebuild one isolation-tree node from exported JSON data."""
        if "f" not in state:
            return IsolationNode(size=int(state["n"]))
        left_state = state["l"]
        right_state = state["r"]
        return IsolationNode(
            size=int(state["n"]),
            feature_index=int(state["f"]),
            split_value=float(state["s"]),
            left=PurePythonIsolationForest._restore_node(left_state),
            right=PurePythonIsolationForest._restore_node(right_state),
        )

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "PurePythonIsolationForest":
        """Restore a fitted forest from its exported JSON-friendly data."""
        if state.get("algorithm") != "PurePythonIsolationForest":
            raise ValueError("The exported model is not a PurePythonIsolationForest.")
        forest = cls(
            n_estimators=int(state["n_estimators"]),
            max_samples=int(state["max_samples"]),
            contamination=float(state["contamination"]),
            random_state=int(state["random_state"]),
        )
        forest.feature_names = [str(name) for name in state["feature_names"]]
        forest.feature_groups = {
            str(group): [int(index) for index in indexes]
            for group, indexes in dict(state["feature_groups"]).items()
        }
        forest.sample_size = int(state["sample_size"])
        forest.max_depth = int(state["max_depth"])
        forest.threshold_ = float(state["threshold"])
        forest.trees = [cls._restore_node(tree) for tree in state["trees"]]
        return forest


def append_experiment_results(new_results: list[dict[str, object]]) -> None:
    """Append the current sensitivity run to the local experiment CSV."""
    EXPERIMENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_frame = pd.DataFrame(new_results)
    if EXPERIMENT_LOG_PATH.exists():
        previous_results = pd.read_csv(EXPERIMENT_LOG_PATH)
        new_frame = pd.concat([previous_results, new_frame], ignore_index=True)
    new_frame.to_csv(EXPERIMENT_LOG_PATH, index=False)


def main() -> None:
    """Fit the forest, compare contamination settings, and save local outputs."""
    for path in (FEATURE_DATA_PATH, PREPROCESSED_DATA_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Could not find {path}. Run features.py and preprocessing.py first.")

    feature_data = pd.read_csv(FEATURE_DATA_PATH)
    encoded_data = pd.read_csv(PREPROCESSED_DATA_PATH)
    matrix = encoded_data[NUMERIC_FEATURE_COLUMNS].copy()
    if len(feature_data) != len(matrix):
        raise ValueError("Feature metadata and preprocessed matrix row counts do not match.")

    preprocessor = ExpensePreprocessor().fit(feature_data[MODEL_FEATURE_COLUMNS])
    if preprocessor.output_columns != list(encoded_data.columns):
        raise ValueError("Preprocessor columns do not match the saved encoded matrix.")

    contamination_default = 0.05
    forest = PurePythonIsolationForest(
        n_estimators=50,
        max_samples=256,
        contamination=contamination_default,
        random_state=42,
    ).fit(matrix)
    scores = forest.score_samples(matrix)

    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    experiment_rows: list[dict[str, object]] = []
    anomaly_indexes_by_rate: dict[float, set[int]] = {}
    for contamination in (0.02, 0.05, 0.10):
        threshold, anomaly_indexes = select_top_anomalies(scores, contamination)
        anomaly_indexes_by_rate[contamination] = anomaly_indexes
        experiment_rows.append(
            {
                "run_id": run_id,
                "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "algorithm": "PurePythonIsolationForest",
                "feature_sampling": "balanced_by_source_field",
                "n_estimators": forest.n_estimators,
                "max_samples": forest.sample_size,
                "random_state": forest.random_state,
                "contamination": contamination,
                "rows": len(matrix),
                "preprocessed_feature_count": encoded_data.shape[1],
                "model_input_features": "|".join(NUMERIC_FEATURE_COLUMNS),
                "model_input_feature_count": matrix.shape[1],
                "score_threshold": threshold,
                "flagged_rows": len(anomaly_indexes),
                "flagged_rate": len(anomaly_indexes) / len(matrix),
                "mean_score": sum(scores) / len(scores),
                "min_score": min(scores),
                "max_score": max(scores),
            }
        )

    append_experiment_results(experiment_rows)

    final_indexes = anomaly_indexes_by_rate[contamination_default]
    results = feature_data[
        ["transaction_id", "transaction_date", "amount", "category", "subcategory", "payment_mode"]
    ].copy()
    results["anomaly_score"] = scores
    results["is_anomaly"] = [index in final_indexes for index in range(len(results))]
    results.sort_values("anomaly_score", ascending=False).to_csv(SCORES_OUTPUT_PATH, index=False)

    artifact = {
        "model": forest.to_dict(),
        "preprocessor": preprocessor.to_dict(),
        "notes": {
            "score_direction": "Higher scores indicate more unusual records.",
            "label_limit": "Unsupervised flags are not verified fraud or confirmed errors.",
            "source_data_license": "Not cleared for public redistribution; keep artifact local.",
        },
    }
    MODEL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT_PATH.write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")

    print(f"Rows analyzed: {len(matrix):,}")
    print(f"Preprocessed columns available: {encoded_data.shape[1]}")
    print(f"Model input features: {', '.join(NUMERIC_FEATURE_COLUMNS)}")
    print(f"Isolation trees: {forest.n_estimators}")
    print("Contamination sensitivity runs:")
    for row in experiment_rows:
        print(
            f"  {row['contamination']:.0%}: {row['flagged_rows']:,} flagged "
            f"(score threshold {row['score_threshold']:.4f})"
        )
    print(f"Experiment log saved to: {EXPERIMENT_LOG_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Scored transactions saved to: {SCORES_OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Model and preprocessing state saved to: {MODEL_OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    print("Review flagged records manually; this dataset has no verified anomaly labels.")
    print("\nPayment methods among 5% flags (metadata only; not model inputs):")
    print(results.loc[results["is_anomaly"], "payment_mode"].value_counts().to_string())
    print("\nPayment methods in all analyzed rows:")
    print(feature_data["payment_mode"].value_counts().to_string())
    print("\nTop 10 records to review:")
    print(results.sort_values("anomaly_score", ascending=False).head(10).to_string(index=False))


if __name__ == "__main__":
    main()
