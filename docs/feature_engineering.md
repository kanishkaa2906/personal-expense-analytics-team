# Feature engineering plan

## Intended model task

The first model will be an unsupervised anomaly detector for day-to-day expense transactions. The source has no verified anomaly labels, so model flags will mean “unusual relative to this dataset,” not fraud or confirmed errors.

## Input population

One row represents one cleaned day-to-day expense. Records grouped as `Transfer/Investment` and income records are excluded from model training. The category-based transfer/investment rule is shared with the EDA code and remains an explicit assumption documented in `eda_decisions.md`.

## Engineered model features

| Feature | Kind | Purpose |
| --- | --- | --- |
| `log_amount` | Numeric | Reduce the influence of the long right tail in transaction amounts. |
| `month_sin`, `month_cos` | Numeric | Represent the annual month cycle without treating December and January as far apart. |
| `is_weekend` | Numeric flag | Distinguish weekend timing from weekday timing. |
| `day_of_week` | Categorical | Let the model learn different patterns across weekdays. |
| `category`, `subcategory`, `payment_mode` | Categorical | Describe the type of purchase and payment method. |

The feature table also keeps `transaction_id`, `transaction_date`, and `amount` as metadata so later model flags can be traced back to readable records. Those metadata fields are not included in `MODEL_FEATURE_COLUMNS` and should not be passed into the model.

Missing subcategories are preserved here. The reusable preprocessing pipeline will fill missing categorical values consistently during model fitting and prediction.
