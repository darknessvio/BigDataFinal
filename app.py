import hashlib
import json
import tempfile
from pathlib import Path

import streamlit as st
from pyspark.ml import PipelineModel
from pyspark.sql import Column, DataFrame, SparkSession, functions as F
from pyspark.storagelevel import StorageLevel


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "data" / "model_output" / "best_model"
MODEL_METADATA_PATH = PROJECT_DIR / "data" / "model_output" / "model_metadata.json"
SAMPLE_FLOWS_PATH = PROJECT_DIR / "500flowstest.csv"
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOAD_ROWS = 100_000
FILTER_COLUMNS = ("proto", "service", "state", "attack_cat", "label", "predicted_label")


def spark_column(name: str) -> Column:
    return F.col("`" + name.replace("`", "``") + "`")


@st.cache_resource
def get_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("UNSW-NB15 Streamlit Dashboard")
        .master("local[2]")
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )


@st.cache_resource
def load_model() -> tuple[PipelineModel, dict]:
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    return PipelineModel.load(str(MODEL_DIR)), metadata


def classify_source(
    source: DataFrame,
    model: PipelineModel,
    feature_columns: list[str],
    imputed_feature_columns: list[str],
) -> tuple[DataFrame, int]:
    missing_columns = [name for name in feature_columns if name not in source.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing model input columns: " + ", ".join(missing_columns)
        )

    row_count = source.limit(MAX_UPLOAD_ROWS + 1).count()
    if row_count == 0:
        raise ValueError("The CSV contains no flow rows.")
    if row_count > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"The CSV exceeds the {MAX_UPLOAD_ROWS:,}-row limit for this local dashboard."
        )

    reserved_columns = {
        "features",
        "scaled_features",
        "rawPrediction",
        "probability",
        "prediction",
        "predicted_label",
        *imputed_feature_columns,
    }
    source = source.drop(*[name for name in source.columns if name in reserved_columns])
    for name in feature_columns:
        source = source.withColumn(name, spark_column(name).cast("double"))
    if "label" in source.columns:
        source = source.withColumn("label", spark_column("label").cast("double"))

    classified = model.transform(source).withColumn(
        "predicted_label", spark_column("prediction").cast("integer")
    )
    internal_columns = [
        name
        for name in (
            "features",
            "scaled_features",
            "rawPrediction",
            "probability",
            "prediction",
            *imputed_feature_columns,
        )
        if name in classified.columns
    ]
    classified = classified.drop(*internal_columns).persist(StorageLevel.DISK_ONLY)
    classified_rows = classified.count()
    return classified, classified_rows


def classify_path(
    path: Path,
    spark: SparkSession,
    model: PipelineModel,
    feature_columns: list[str],
    imputed_feature_columns: list[str],
) -> tuple[DataFrame, int]:
    source = (
        spark.read.option("header", "true")
        .option("inferSchema", "true")
        .option("mode", "FAILFAST")
        .csv(str(path))
    )
    return classify_source(source, model, feature_columns, imputed_feature_columns)


def classify_upload(
    content: bytes,
    spark: SparkSession,
    model: PipelineModel,
    feature_columns: list[str],
    imputed_feature_columns: list[str],
) -> tuple[DataFrame, int]:
    with tempfile.TemporaryDirectory(prefix="unsw-upload-") as temp_dir:
        csv_path = Path(temp_dir) / "uploaded_flows.csv"
        csv_path.write_bytes(content)
        return classify_path(
            csv_path, spark, model, feature_columns, imputed_feature_columns
        )


def category_filter(frame: DataFrame, field: str) -> DataFrame:
    rows = (
        frame.groupBy(spark_column(field).cast("string").alias("_filter_value"))
        .count()
        .orderBy(F.desc("count"))
        .limit(31)
        .collect()
    )
    top_values = [row["_filter_value"] for row in rows[:30]]
    labels = ["All values"]
    value_by_label = {}
    for value in top_values:
        label = "(null)" if value is None else str(value)
        if label in {"All values", "Other values"} or label in value_by_label:
            label = f"Value: {label}"
        while label in value_by_label or label in {"All values", "Other values"}:
            label = f"Value: {label}"
        labels.append(label)
        value_by_label[label] = value
    if len(rows) > 30:
        labels.append("Other values")

    selected = st.sidebar.selectbox(
        field.replace("_", " ").title(),
        labels,
        key=f"filter_{field}",
    )
    if selected == "All values":
        return frame
    if selected == "Other values":
        field_value = spark_column(field).cast("string")
        other_values = [value for value in top_values if value is not None]
        other_condition = ~field_value.isin(other_values)
        if None in top_values:
            other_condition = other_condition & field_value.isNotNull()
        return frame.filter(other_condition)
    if value_by_label[selected] is None:
        return frame.filter(spark_column(field).isNull())
    return frame.filter(
        spark_column(field).cast("string") == F.lit(value_by_label[selected])
    )


def csv_download(frame: DataFrame) -> bytes:
    with tempfile.TemporaryDirectory(prefix="unsw-predictions-") as temp_dir:
        output_dir = Path(temp_dir) / "classified"
        (
            frame.coalesce(1)
            .write.mode("overwrite")
            .option("header", "true")
            .csv(str(output_dir))
        )
        part_files = list(output_dir.glob("part-*.csv"))
        if not part_files:
            raise RuntimeError("Spark did not create a classified CSV output file.")
        return part_files[0].read_bytes()


st.set_page_config(
    page_title="UNSW-NB15 Intrusion Dashboard",
    page_icon="🛡️",
    layout="wide",
)

st.title("UNSW-NB15 Network Intrusion Dashboard")
st.caption(
    "Explore held-out UNSW-NB15 flows or upload a CSV to classify flows with the "
    "saved Spark ML model."
)

if not MODEL_DIR.is_dir() or not MODEL_METADATA_PATH.is_file():
    st.error(
        "The trained model is not available. Run all cells in `notebook 3.ipynb` "
        "from the project folder to save it under `data/model_output/best_model`."
    )
    st.stop()

if not SAMPLE_FLOWS_PATH.is_file():
    st.error(
        "`500flowstest.csv` is missing. Run the model preparation and export cells "
        "in `notebook 3.ipynb` to create the held-out sample."
    )
    st.stop()

spark = get_spark()
model, model_metadata = load_model()
feature_columns = model_metadata["feature_columns"]
imputed_feature_columns = model_metadata["imputed_feature_columns"]

st.subheader("Choose a CSV file from your device")
st.markdown(
    "Select a file using the picker below. If you leave it empty, the dashboard "
    "uses the included `500flowstest.csv` sample."
)
uploaded_file = st.file_uploader(
    "Choose flows CSV",
    type=["csv"],
    help=(
        "Browse your device and select a CSV. Include every model feature column; "
        "the label column is optional."
    ),
)

if uploaded_file is not None:
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        st.error(f"Uploads are limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        st.stop()
    upload_bytes = uploaded_file.getvalue()
    source_key = hashlib.sha256(upload_bytes).hexdigest()
    source_name = uploaded_file.name
else:
    upload_bytes = None
    source_key = f"sample:{SAMPLE_FLOWS_PATH.stat().st_mtime_ns}"
    source_name = SAMPLE_FLOWS_PATH.name

if st.session_state.get("source_key") != source_key:
    previous_frame = st.session_state.get("classified_frame")
    if previous_frame is not None:
        previous_frame.unpersist()
    st.session_state.pop("classified_frame", None)
    st.session_state.pop("download_payload", None)
    try:
        with st.spinner("Loading flows and running the intrusion classifier..."):
            if upload_bytes is None:
                classified_frame, classified_rows = classify_path(
                    SAMPLE_FLOWS_PATH,
                    spark,
                    model,
                    feature_columns,
                    imputed_feature_columns,
                )
            else:
                classified_frame, classified_rows = classify_upload(
                    upload_bytes,
                    spark,
                    model,
                    feature_columns,
                    imputed_feature_columns,
                )
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.session_state["classified_frame"] = classified_frame
    st.session_state["classified_rows"] = classified_rows
    st.session_state["source_key"] = source_key
    st.session_state["source_name"] = source_name

classified_frame = st.session_state["classified_frame"]
st.caption(
    f"Data source: `{st.session_state['source_name']}` · "
    f"Rows classified: {st.session_state['classified_rows']:,}"
)

if st.sidebar.button("Reset filters"):
    for field in FILTER_COLUMNS:
        st.session_state.pop(f"filter_{field}", None)

filtered_frame = classified_frame
for filter_field in FILTER_COLUMNS:
    if filter_field in filtered_frame.columns:
        filtered_frame = category_filter(filtered_frame, filter_field)

summary = filtered_frame.agg(
    F.count(F.lit(1)).alias("total_flows"),
    F.sum(F.when(spark_column("predicted_label") == 1, 1).otherwise(0)).alias(
        "predicted_attacks"
    ),
).first()
total_flows = int(summary["total_flows"] or 0)
predicted_attacks = int(summary["predicted_attacks"] or 0)
predicted_attack_share = predicted_attacks / total_flows if total_flows else 0.0

st.subheader("Key indicators")
kpi_columns = st.columns(4)
kpi_columns[0].metric("Flows", f"{total_flows:,}")
kpi_columns[1].metric("Predicted attacks", f"{predicted_attacks:,}")
kpi_columns[2].metric("Predicted attack share", f"{predicted_attack_share:.1%}")

actual_label_count = 0
observed_accuracy = None
if "label" in filtered_frame.columns:
    actual_label = spark_column("label").cast("double")
    label_metrics = filtered_frame.agg(
        F.sum(F.when(actual_label.isin(0.0, 1.0), 1).otherwise(0)).alias(
            "labeled_flows"
        ),
        F.sum(
            F.when(
                actual_label.isin(0.0, 1.0)
                & (actual_label == spark_column("predicted_label").cast("double")),
                1,
            ).otherwise(0)
        ).alias("correct_predictions"),
    ).first()
    actual_label_count = int(label_metrics["labeled_flows"] or 0)
    if actual_label_count:
        observed_accuracy = (
            int(label_metrics["correct_predictions"] or 0) / actual_label_count
        )
        kpi_columns[3].metric("Accuracy (labeled rows)", f"{observed_accuracy:.1%}")
    else:
        kpi_columns[3].metric("Accuracy", "N/A")
else:
    kpi_columns[3].metric("Accuracy", "Labels not provided")

st.subheader("Traffic and prediction charts")
chart_columns = st.columns(2)
prediction_distribution = (
    filtered_frame.groupBy("predicted_label")
    .count()
    .orderBy("predicted_label")
    .toPandas()
)
if not prediction_distribution.empty:
    prediction_distribution["Class"] = prediction_distribution[
        "predicted_label"
    ].map({0: "Normal", 1: "Attack"})
    with chart_columns[0]:
        st.markdown("**Predicted class distribution**")
        st.bar_chart(prediction_distribution, x="Class", y="count")
else:
    chart_columns[0].info("No rows match the selected filters.")

if "proto" in filtered_frame.columns:
    protocol_counts = (
        filtered_frame.groupBy("proto")
        .count()
        .orderBy(F.desc("count"))
        .limit(12)
        .toPandas()
    )
    if protocol_counts.empty:
        chart_columns[1].info("No protocol rows match the selected filters.")
    else:
        with chart_columns[1]:
            st.markdown("**Top protocols by flow count**")
            st.bar_chart(protocol_counts, x="proto", y="count")
else:
    chart_columns[1].info("Protocol data is not present in this CSV.")

if "attack_cat" in filtered_frame.columns:
    category_counts = (
        filtered_frame.filter(spark_column("attack_cat").isNotNull())
        .groupBy("attack_cat")
        .count()
        .orderBy(F.desc("count"))
        .limit(12)
        .toPandas()
    )
    if not category_counts.empty:
        st.markdown("**Attack categories in the supplied data**")
        st.bar_chart(category_counts, x="attack_cat", y="count")

if actual_label_count:
    confusion_counts = (
        filtered_frame.filter(spark_column("label").cast("double").isin(0.0, 1.0))
        .groupBy(spark_column("label").cast("integer").alias("actual_label"))
        .pivot("predicted_label", [0, 1])
        .count()
        .fillna(0)
        .orderBy("actual_label")
        .toPandas()
    )
    st.markdown("**Actual vs predicted flows**")
    st.dataframe(confusion_counts, hide_index=True)

st.subheader("Findings")
if total_flows == 0:
    st.info("No flows remain after filtering.")
else:
    findings = [
        f"The model flagged {predicted_attacks:,} of {total_flows:,} displayed flows "
        f"({predicted_attack_share:.1%}) as attacks."
    ]
    if "proto" in filtered_frame.columns:
        top_protocol = (
            filtered_frame.groupBy("proto")
            .count()
            .orderBy(F.desc("count"))
            .first()
        )
        if top_protocol is not None:
            findings.append(
                f"The most common protocol is `{top_protocol['proto']}` "
                f"({top_protocol['count']:,} flows)."
            )
    if observed_accuracy is not None:
        findings.append(
            f"On {actual_label_count:,} rows with binary ground-truth labels, "
            f"observed accuracy is {observed_accuracy:.1%}."
        )
    for finding in findings:
        st.markdown(f"- {finding}")

st.subheader("Classified rows")
st.caption("Download the full classified input, not just the filtered dashboard view.")
if st.button("Prepare classified CSV"):
    with st.spinner("Preparing the classified CSV..."):
        st.session_state["download_payload"] = csv_download(classified_frame)
if st.session_state.get("download_payload") is not None:
    filename = Path(st.session_state["source_name"]).stem + "_classified.csv"
    st.download_button(
        "Download predictions",
        data=st.session_state["download_payload"],
        file_name=filename,
        mime="text/csv",
    )

st.caption(
    "Predictions are exploratory, not a substitute for security monitoring or "
    "incident-response review."
)
