# Data source and reuse notes

## Source

- Dataset: [Daily Transactions Dataset](https://www.kaggle.com/datasets/prasad22/daily-transactions-dataset)
- Publisher shown on Kaggle: Prasad Patil (`prasad22`)
- Downloaded file: `Daily Household Transactions.csv`
- Retrieval date: 2026-11-28
- Dataset page describes the records as dummy transactions for one individual and lists 2,400+ transactions from 2015 to 2018.
- Fields: `Date`, `Mode`, `Category`, `Subcategory`, `Note`, `Amount`, `Income/Expense`, and `Currency`.

## License status

Kaggle displays **“Other (specified in description)”** as the license. The visible dataset description does not provide the additional license terms. Kaggle's dataset guidance says that publishers selecting this option should state the license in the description. Until the terms are confirmed, keep the downloaded source CSV local and do not commit or redistribute it.

The repository's `.gitignore` excludes files in `data/raw/` for this reason. The repository includes `data/sample/transactions_synthetic_sample.csv`, generated from scratch for public demonstrations. It contains no source-dataset rows; see [sample_data.md](sample_data.md).

## Known data caveats

- Date values use more than one format and may omit the time.
- Category and subcategory text is not consistently capitalized.
- Records include `Income`, `Expense`, and `Transfer-Out`; transfers should not be counted as day-to-day spending.
- The dataset is described as dummy data, so insights illustrate the workflow and should not be presented as findings about a real household.
