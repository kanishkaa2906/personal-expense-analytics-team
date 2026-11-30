# Cleaning and validation decisions

The raw CSV is kept unchanged in the local `data/raw/` folder. The cleaning script writes separate processed outputs so each decision can be reviewed and repeated.

| Issue | Decision | Reason |
| --- | --- | --- |
| Column names contain spaces and punctuation | Rename them to lowercase `snake_case` | Makes the columns easier to use consistently in Python. |
| Text fields may contain surrounding spaces | Trim surrounding whitespace | Prevents values that differ only by spaces from being treated as separate categories. |
| Dates include day/month/year values, with some times omitted | Parse with `dayfirst=True` and mixed-format support | Matches the source's India-focused date convention and handles both date-only and date-time rows. |
| Amounts are read as text by CSV tools | Convert to numeric and stop if missing or not positive | Prevents invalid amounts from silently entering totals. |
| `Income/Expense` values identify Expense, Income, or Transfer-Out | Validate these allowed values and retain all three | Transfers are useful records but should not be counted as everyday spending. |
| Notes and subcategories are blank in some rows | Preserve missing values | The source does not provide enough information to safely invent replacements. Model-specific imputing can be added later in the reusable preprocessing pipeline. |
| Exact duplicate transaction rows exist | Save all rows in duplicate groups for review; remove only repeated copies from the clean file | Avoids double-counting while preserving an audit file and the untouched raw source. |

The script stops with a clear error if it finds invalid dates, missing or non-positive amounts, or unexpected transaction types. It does not silently discard those rows.

## First run results

The first cleaning run processed 2,461 source rows. It removed 9 repeated copies from the analysis-ready file and saved all 18 rows from the duplicate groups for review. The cleaned file contains 2,452 rows. It preserves 629 missing subcategories and 512 missing notes rather than filling them with invented values.
