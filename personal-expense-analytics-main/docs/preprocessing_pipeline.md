# Reusable preprocessing pipeline

`ExpensePreprocessor` provides `fit`, `transform`, and `fit_transform` methods without importing scikit-learn or SciPy.

- Numeric inputs use medians learned from the rows passed to `fit`.
- Categorical fields are trimmed, missing values become `Unknown`, and each learned value becomes a one-hot column.
- Categories not seen during fitting map to the `Unknown` column during transformation.
- The same learned medians and category vocabularies are reused for future data; they are not recalculated in `transform`.
- The original transaction ID, date, and amount stay outside this matrix as readable metadata.

This pipeline is used because Windows Application Control blocked SciPy's `_flapack` DLL in the current environment. The project uses installed pandas and Python's standard library, and does not attempt to disable or bypass that policy.
