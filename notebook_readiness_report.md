# UNSW-NB15 Notebook Readiness Review

## Status

Notebook 3 performs Spark-based EDA, compares three binary classifiers, and saves the selected Spark ML pipeline for the Streamlit dashboard. The dashboard can classify the included 500-row held-out CSV or a compatible user-uploaded CSV.

## Evaluation and leakage notes

- The 80/20 split hashes numeric predictor values, so identical feature vectors stay in the same partition. The target label is not part of this split key.
- Training and model-test data are each sampled at 4% per class to reduce local resource use. This means model metrics are exploratory and may differ from full-data results.
- Random Forest was selected on the included sampled train/test exports: 99.07% accuracy, 95.89% attack F1, and 99.95% ROC AUC.
- A feature-grouped random holdout does not replace a time-, source-, or capture-based holdout. Verify feature provenance before making deployment claims.

## Dashboard handoff

The notebook writes `500flowstest.csv` with 500 rows from the held-out split, plus the selected model and required feature list under `data/model_output/`. The Streamlit dashboard uses those artifacts for its default demonstration and CSV classification workflow. See `dashboard_report.md` for the concise project summary.

## Validation

Confirmed the notebook's code cells parse, validated the train/test exports against the split rule, generated and counted exactly 500 held-out rows, trained and saved the selected Spark model, and exercised the dashboard with both the sample and an uploaded CSV.
