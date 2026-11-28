"""Save the APPROVED model as a versioned BentoML model (spec 12.2).

BentoML has its own "model store" (folder ~/bentoml/models). Every save gets a
new version tag, e.g. retail-sales-forecaster:7ab3kxq. `bentoml build` then copies
exactly one of these versions into the Bento (the serving artifact), so a Bento
always contains one known model.

What is saved together (one versioned unit):
  * the scikit-learn model
  * the feature snapshot (latest_store_item_stats.parquet) the model needs at serving time
  * metadata: MLflow registry version, git commit, data version, ...

Where the model comes from (configs/bento_config.yaml -> source):
  mlflow - the MLflow Model Registry: the version that has the approved alias
           ("production", set by src/models/promote.py). Needs the MLFLOW_* values in .env.
  local  - models/model.joblib from the DVC pipeline; its registry version is the
           "registered_version" written by src/models/evaluate.py to reports/metrics.json.
           Used by CI to test the packaging without credentials.

Rollback: `python -m src.models.promote --rollback --to-version N` moves the "production"
alias -> run this loader again -> `bentoml build` -> the Bento now serves version N.

Run:  python -m src.serving.model_loader                 (source from the config)
      python -m src.serving.model_loader --source local
"""

import argparse
import json
import os
import sys

import bentoml
import joblib
import pandas as pd

from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_from_files(pipeline_cfg: dict) -> tuple:
    """Model + metadata from the DVC-tracked files (dvc pull / dvc repro)."""
    model = joblib.load(project_path(pipeline_cfg["model"]["model_path"]))
    metadata = json.loads(project_path(pipeline_cfg["model"]["metadata_path"]).read_text())
    metrics = json.loads(project_path(pipeline_cfg["reports"]["metrics_file"]).read_text())
    metadata["model_version"] = str(metrics.get("registered_version", "unknown"))
    return model, metadata


def load_from_mlflow(pipeline_cfg: dict, alias: str) -> tuple:
    """Model from the MLflow Model Registry: the version that carries `alias`."""
    # Imported here so the "local" path works without MLflow credentials
    import mlflow

    from src.models.mlflow_utils import setup_mlflow

    setup_mlflow(pipeline_cfg)
    name = pipeline_cfg["mlflow"]["registered_model_name"]
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(name, alias)
    run = client.get_run(version.run_id)
    model = mlflow.sklearn.load_model(f"models:/{name}/{version.version}")
    metadata = {
        "model_version": str(version.version),
        "mlflow_alias": alias,
        "mlflow_run_id": version.run_id,
        "model_type": run.data.tags.get("model_type"),
        "git_commit": run.data.tags.get("git_commit"),
        "data_version_md5": run.data.tags.get("data_version_md5"),
    }
    return model, metadata


def mlflow_is_configured() -> bool:
    """True when .env (or the shell) points MLflow at the DagsHub registry."""
    # Imported here: python-dotenv is a training/dev library, not part of the serving image
    from dotenv import load_dotenv

    load_dotenv(project_path(".env"))
    return bool(os.getenv("MLFLOW_TRACKING_URI"))


def save_bento_model(model, stats: pd.DataFrame, metadata: dict, source: str) -> bentoml.Model:
    """Store model + feature snapshot + metadata as ONE new BentoML model version."""
    bento_cfg = load_config("bento_config.yaml")
    # BentoML metadata must be simple values -> keep the fields /model-info shows
    keep = ["model_version", "model_type", "mlflow_alias", "mlflow_run_id",
            "git_commit", "data_version_md5", "trained_at"]
    clean_metadata = {}
    for key in keep:
        if metadata.get(key) is not None:
            clean_metadata[key] = str(metadata[key])
    clean_metadata["source"] = source
    clean_metadata["history_as_of_date"] = str(pd.Timestamp(stats["as_of_date"].max()).date())

    return bentoml.sklearn.save_model(
        bento_cfg["bentoml_model_name"],
        model,
        labels={"model_version": clean_metadata["model_version"], "source": source},
        metadata=clean_metadata,
        custom_objects={"stats": stats},     # feature snapshot travels WITH the model
    )


def main() -> None:
    pipeline_cfg = load_config()
    api_cfg = load_config("api_config.yaml")
    bento_cfg = load_config("bento_config.yaml")

    parser = argparse.ArgumentParser(description="Save the approved model to the BentoML model store")
    parser.add_argument("--source", choices=["local", "mlflow"], default=bento_cfg["source"])
    args = parser.parse_args()

    stats_path = project_path(api_cfg["stats_path"])
    if not stats_path.exists():
        logger.error("Missing %s - run `dvc pull` first", stats_path)
        sys.exit(1)
    stats = pd.read_parquet(stats_path)

    if args.source == "mlflow" and not mlflow_is_configured():
        logger.error("MLflow registry not configured: copy .env.example to .env and fill in your "
                     "DagsHub username + token (or use --source local)")
        sys.exit(1)

    try:
        if args.source == "mlflow":
            model, metadata = load_from_mlflow(pipeline_cfg, bento_cfg["approved_alias"])
        else:
            model, metadata = load_from_files(pipeline_cfg)
    except Exception:
        logger.exception("Could not load the model from '%s'", args.source)
        sys.exit(1)

    saved = save_bento_model(model, stats, metadata, args.source)
    logger.info("Saved BentoML model %s (registry version %s, source %s)",
                saved.tag, metadata["model_version"], args.source)


if __name__ == "__main__":
    main()
