# UNSW-NB15 Notebook Readiness Review

## Status

The notebook is a PySpark EDA and model-analysis notebook with aggregate DataFrames that can serve as inputs to a future dashboard. It does not build a dashboard or save its outputs for another process, so it is not yet a complete dashboard data pipeline.

## Leakage and evaluation review

- The previous row-level `randomSplit` could put duplicate model inputs in both training and test data, making evaluation optimistic.
- The model split now assigns rows deterministically by a hash of the numeric predictor vector. Identical model input vectors therefore remain in the same partition. The target label is not part of the split key.
- The numeric model features exclude `label`, `attack_cat`, and `id`. Imputation and scaling remain inside the Spark ML pipeline, which is fitted only on training data.
- This does not prevent leakage between highly similar flows or from dataset features computed using broader temporal/context information. For deployment claims, verify feature provenance and use a source-, capture-, or time-based holdout if the required identifiers are available.
- The notebook compares models on one held-out split and does not tune thresholds or report confidence intervals. Treat its metrics as exploratory rather than production performance.

## Dashboard handoff

The notebook creates `dashboard_kpis`, `dashboard_category_summary`, and `dashboard_protocol_summary` as Spark DataFrames, plus `model_comparison` and `best_model_name`. These are currently in memory only. A separate dashboard needs a shared, versioned storage target and a defined refresh strategy. Attack share also depends on labels being available, which may not be true for live traffic.

## Validation and limitation

Confirmed the edited notebook parses as nbformat 4 JSON and all 15 Python code cells parse successfully. A full Spark execution and dataset-specific leakage/profile audit could not be completed because PySpark is not installed in the selected notebook kernel; no dataset statistics or model scores are claimed here. Java is available, but a Spark run still requires PySpark and sufficient local/cluster resources.
