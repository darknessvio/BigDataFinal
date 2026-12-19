# UNSW-NB15 Intrusion Detection Dashboard

This project uses PySpark to explore UNSW-NB15 network-flow data, compare binary intrusion-detection models, and classify flows in a Streamlit dashboard.

## What is included

- `notebook 3.ipynb` — Spark data inspection, cleaning, EDA, model comparison, and dashboard data/model exports.
- `app.py` — Streamlit dashboard with CSV upload, Spark predictions, filters, KPIs, charts, findings, and classified-CSV download.
- `500flowstest.csv` — 500 labelled flows from the deterministic held-out partition. The notebook's training split excludes flows with the same numeric feature vectors.
- `data/model_output/best_model/` — saved Spark ML pipeline selected by attack-class F1 (ROC AUC breaks ties).
- `data/model_output/model_metadata.json` — model name and required feature columns.
- `dashboard_report.md` — concise summary and evaluation notes.
- `unsw_nb15_raw.parquet` — the source data. The notebook does not overwrite it.

## Requirements

- Python 3.10 or later.
- Java 17 or later for Spark 4.
- 8 GB RAM is supported by the sampled model workflow; close other memory-heavy applications while training.

Install the Python packages in a virtual environment from the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In Windows PowerShell, activate with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Run the notebook

Open `notebook 3.ipynb` in Jupyter or VS Code and run its cells from top to bottom with the working directory set to this project folder. It reads `unsw_nb15_raw.parquet`, performs Spark-based EDA, trains three models on a 4% stratified sample of a deterministic 80/20 feature-grouped split, and chooses the best model using attack F1 with ROC AUC as a tie-breaker.

The notebook writes:

- `data/model_output/train.csv` and `test.csv` — sampled numeric model inputs and labels.
- `data/model_output/best_model/` and `model_metadata.json` — the selected model for the app.
- `500flowstest.csv` — 500 full flow records from the held-out split.
- `data/dashboard/` — aggregated traffic and model-comparison CSVs.

The notebook configures a 6 GB Spark driver heap. On an 8 GB computer, close other memory-heavy programs before running it. If the notebook still runs out of memory, change `spark.driver.memory` to `4g` in its Spark setup cell and restart the kernel before rerunning.

## Run the dashboard

From the project directory, start Streamlit:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`). By default, the app classifies `500flowstest.csv` and shows its available ground-truth evaluation. To classify a file from your device, click **Choose flows CSV** near the top of the dashboard, browse to the CSV, and select it. The file must contain all feature columns listed in `data/model_output/model_metadata.json`; the `label` column is optional. When labels are present, the dashboard reports observed accuracy. Uploads are limited to 25 MB and 100,000 rows for local use.

The dashboard offers filters for available protocol, service, state, attack-category, label, and predicted-label columns. Use **Prepare classified CSV** and **Download predictions** to export predictions for the complete input, regardless of the dashboard filters.

## Notes

- Run the notebook before the dashboard if the saved model or the 500-row sample is missing.
- The app runs Spark 4.3 locally with two worker threads and a 3 GB driver heap. The PySpark version is pinned to match the saved Spark ML pipeline.
- The 500-row evaluation is a small illustrative holdout, not a production performance guarantee. Use a time-, source-, or capture-based validation split for deployment claims.
- The Streamlit model only accepts the trained numeric features; uploaded categorical columns are preserved in output but are not model inputs.
