# Project checks

The repeatable checks use small synthetic in-memory rows rather than the downloaded Kaggle CSV. They cover:

- median imputation and `Unknown` encoding for missing or unseen categories;
- export and restoration of the preprocessing state;
- export and restoration of the pure-Python Isolation Forest, with the restored model returning the same scores and predictions.
- repeatable generation of the public sample, duplicate review, and a clean-to-features-to-model smoke path.

Run them from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The checks do not require scikit-learn, SciPy, model output files, or the raw dataset.
