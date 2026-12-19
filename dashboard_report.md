# UNSW-NB15 Dashboard Report

## Deliverable

The Streamlit dashboard loads the selected PySpark ML pipeline, classifies the included 500-row held-out sample by default, and supports CSV uploads. It displays flow and predicted-attack KPIs, available evaluation accuracy, protocol and prediction charts, category/label filters, and short data-driven findings. Classified input rows can be downloaded as CSV.

## Training and evaluation

Notebook 3 uses the 2,280,090-row, 49-column UNSW-NB15 Parquet dataset. Its model stage makes a deterministic 80/20 split using a hash of numeric predictors, keeping identical predictor vectors in one partition. It samples 4% per class from each partition to limit local memory use, compares Logistic Regression, Random Forest, and Spark Gradient-Boosted Trees, then selects by attack F1 with ROC AUC as a tie-breaker. On the included sampled train/test exports, Random Forest was selected (99.07% accuracy, 95.89% attack F1, 99.95% ROC AUC). The fitted winner and its feature metadata are saved for the app.

`500flowstest.csv` contains exactly 500 full flow records from the held-out feature-hash partition, not from the training partition. Its `label` field supplies ground truth for the dashboard's small-sample evaluation.

## Limitations

The 500-row holdout is useful for demonstrating the workflow but is not sufficient to establish production performance. The feature-grouped random split is not a time-, source-, or capture-based holdout; related traffic and dataset context may still make metrics optimistic. Uploaded CSVs must contain all model feature columns with compatible numeric values. Predictions should be treated as an analytical aid, not an automated security response.
