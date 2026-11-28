"""Monitoring: is the new data still like the training data, and is the model still good?

1. DATA QUALITY : the new batch must pass the same Pandera validation as training data.
2. DATA DRIFT   : Evidently compares the distribution of key columns
                  (reference = the same calendar period last year, current = new batch).
3. PERFORMANCE  : the production model predicts the new batch; we know the true sales
                  (labels), so we measure its SMAPE.
Decision: retrain if enough columns drifted OR the SMAPE is above the limit.
Outputs: reports/monitoring/drift_report.html (Evidently) + drift_summary.json (the decision).

Run:  python -m src.monitoring.monitor
"""

import json
import sys

import joblib
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.data.ingestion import load_raw_data
from src.data.validation import validate_sales
from src.features.preprocessing import FEATURE_COLUMNS, TARGET, build_features
from src.models.metrics import smape
from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def features_for_batch(history: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    """Rolling features need the previous 28 days, so we put recent history in front
    of the batch, build features, then keep only the batch days."""
    recent = history[history["date"] > history["date"].max() - pd.Timedelta(days=60)]
    features = build_features(pd.concat([recent, batch], ignore_index=True))
    return features[features["date"] >= batch["date"].min()].reset_index(drop=True)


def same_period_last_year(history: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    """Reference data = the SAME calendar period one year earlier.
    Sales are seasonal (Jan-Mar is quieter than Oct-Dec), so comparing different months
    would always look like drift. Comparing like with like only flags REAL changes."""
    one_year = pd.Timedelta(days=364)   # 52 weeks -> same weekdays as the batch
    start = batch["date"].min() - one_year
    end = batch["date"].max() - one_year
    features = build_features(history)
    return features[(features["date"] >= start) & (features["date"] <= end)].reset_index(drop=True)


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, mon_cfg: dict, html_path) -> dict:
    columns = mon_cfg["drift_columns"]
    drift_share_threshold = mon_cfg["drift_share_threshold"]
    preset = DataDriftPreset(drift_share=drift_share_threshold, method=mon_cfg["drift_method"],
                             threshold=mon_cfg["column_drift_threshold"])
    snapshot = Report([preset]).run(current_data=current[columns], reference_data=reference[columns])
    snapshot.save_html(str(html_path))

    columns_result, share = {}, 0.0
    for metric in snapshot.dict()["metrics"]:
        name, config, value = metric["metric_name"], metric["config"], metric["value"]
        if name.startswith("DriftedColumnsCount"):
            share = float(value["share"])
        elif name.startswith("ValueDrift"):
            # p-value tests: drift if p < threshold; distance metrics: drift if distance >= threshold
            is_p_value = "p_value" in config["method"]
            drifted = value < config["threshold"] if is_p_value else value >= config["threshold"]
            columns_result[config["column"]] = {"method": config["method"], "score": round(float(value), 4),
                                                "threshold": config["threshold"], "drifted": bool(drifted)}
    return {"drifted_share": share, "dataset_drift": share >= drift_share_threshold, "columns": columns_result}


def decide_retraining(drift: dict, production_smape: float, max_smape: float) -> tuple[bool, list[str]]:
    reasons = []
    if drift["dataset_drift"]:
        reasons.append(f"data drift in {drift['drifted_share']:.0%} of monitored columns")
    if production_smape > max_smape:
        reasons.append(f"production SMAPE {production_smape:.2f} > limit {max_smape}")
    return len(reasons) > 0, reasons


def main() -> None:
    cfg = load_config()
    mon = cfg["monitoring"]
    out_dir = project_path(mon["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    batch = load_raw_data(project_path(mon["new_batch_path"]))
    passed, errors = validate_sales(batch)
    if not passed:
        logger.error("New batch FAILED data validation: %s", errors)
        (out_dir / "drift_summary.json").write_text(
            json.dumps({"data_quality_passed": False, "errors": errors, "retrain_needed": False}, indent=2),
            newline="\n")
        sys.exit(1)

    history = pd.read_parquet(project_path(cfg["data"]["validated_path"]))
    current = features_for_batch(history, batch)
    reference = same_period_last_year(history, batch)

    drift = detect_drift(reference, current, mon, out_dir / "drift_report.html")

    model = joblib.load(project_path(cfg["model"]["model_path"]))
    production_smape = smape(current[TARGET], model.predict(current[FEATURE_COLUMNS]).clip(min=0))
    retrain, reasons = decide_retraining(drift, production_smape, mon["max_production_smape"])

    summary = {
        "data_quality_passed": True,
        "batch_rows": len(batch),
        "batch_period": [str(batch["date"].min().date()), str(batch["date"].max().date())],
        "drift": drift,
        "production_smape_on_batch": round(production_smape, 2),
        "retrain_needed": retrain,
        "reasons": reasons,
    }
    (out_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), newline="\n")
    logger.info("Drift share %.0f%% | production SMAPE on new batch %.2f%% | retrain needed: %s %s",
                drift["drifted_share"] * 100, production_smape, retrain, reasons)


if __name__ == "__main__":
    main()
