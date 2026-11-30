# Exploratory analysis decisions

## Spending versus transfers and investments

The dataset's `Income/Expense` field labels some large investment-like records as `Expense`. If all of those rows were counted as day-to-day spending, the largest category would be `Money transfer`, which would make the spending dashboard misleading.

The EDA script preserves the source `transaction_type` and adds a temporary analysis grouping:

- `Expense` remains day-to-day spending unless the category is `Money transfer`, `Investment`, `Public Provident Fund`, or `Recurring Deposit`.
- `Income` remains income.
- Existing `Transfer-Out` rows and expense rows in those four categories are grouped as `Transfer/Investment`.

This grouping is an interpretation based on category names, not verified transaction purpose. The dashboard and report must describe it as an assumption. Later, users can refine the mapping or compare results with and without it.

## First profile supporting the rule

The cleaned data contains 174 rows marked `Expense` across the four categories above, totaling INR 988,386.90. The categories are `Money transfer` (43 rows, INR 606,528.90), `Investment` (101 rows, INR 269,858.00), `Public Provident Fund` (8 rows, INR 90,000.00), and `Recurring Deposit` (22 rows, INR 22,000.00).

The charts keep these rows out of day-to-day expense totals and show them in a separate transfer/investment group. The original labels remain available for audit.

## First EDA results

After this category-based grouping, the 2,452 cleaned records contain INR 966,993.63 in day-to-day expenses, INR 3,042,397.35 in income, and INR 2,753,167.80 in combined transfer/investment activity. Transportation is the largest day-to-day expense category at INR 169,053.78, followed by Household at INR 161,645.58. January 2018 is the highest-expense month in the dataset.

These are descriptive results from the dataset's dummy transactions, not claims about actual household finances. The figures and charts are generated locally and remain excluded from Git while the dataset's reuse terms are unclear.
