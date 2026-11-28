"""Controlled model PROMOTION and ROLLBACK using MLflow Model Registry aliases.

Aliases (labels pointing at a model version):
  candidate  - passed the quality gate in evaluate.py (set there)
  production - the version that should be served
  previous   - the production version before the last promotion (for rollback)

Promotion rule (predefined criteria): both models are evaluated on the SAME latest
test data; the candidate replaces production only if its SMAPE is lower by at least
`promotion.min_improvement` points. If there is no production model yet, the
candidate is promoted.

Run:  python -m src.models.promote              # compare candidate vs production, promote if better
      python -m src.models.promote --rollback   # production -> previous version
      python -m src.models.promote --rollback --to-version 6   # -> a specific approved version
"""

import argparse
import json

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException

from src.features.preprocessing import FEATURE_COLUMNS, TARGET
from src.models.metrics import smape
from src.models.mlflow_utils import setup_mlflow
from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def version_for(client, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None  # alias not set yet


def smape_of_version(name: str, version: str, test: pd.DataFrame) -> float:
    model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    return smape(test[TARGET], model.predict(test[FEATURE_COLUMNS]).clip(min=0))


def should_promote(candidate_smape: float, production_smape: float | None, min_improvement: float) -> bool:
    if production_smape is None:
        return True
    return candidate_smape <= production_smape - min_improvement


def promote(client, name: str, new_version: str, old_version: str | None) -> None:
    if old_version:
        client.set_registered_model_alias(name, "previous", old_version)
    client.set_registered_model_alias(name, "production", new_version)
    client.delete_registered_model_alias(name, "candidate")  # it is production now


def rollback(client, name: str, to_version: str | None = None) -> tuple[str, str]:
    """production -> 'previous' version, or -> a specific known-good version (to_version)."""
    current = version_for(client, name, "production")
    target = to_version or version_for(client, name, "previous")
    if target is None:
        raise RuntimeError("No 'previous' version to roll back to")
    client.set_registered_model_alias(name, "production", target)
    client.set_registered_model_alias(name, "previous", current)
    return current, target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--to-version", default=None, help="with --rollback: a specific approved version")
    args = parser.parse_args()

    cfg = load_config()
    setup_mlflow(cfg)
    client = mlflow.MlflowClient()
    name = cfg["mlflow"]["registered_model_name"]

    if args.rollback:
        old, new = rollback(client, name, args.to_version)
        logger.info("ROLLBACK: production moved from version %s back to version %s", old, new)
        return

    candidate = version_for(client, name, "candidate")
    production = version_for(client, name, "production")
    if candidate is None or candidate == production:
        logger.info("No new candidate to compare (production = version %s)", production)
        return

    test = pd.read_parquet(project_path(cfg["data"]["processed_dir"]) / "test.parquet")
    candidate_smape = smape_of_version(name, candidate, test)
    production_smape = smape_of_version(name, production, test) if production else None
    promoted = should_promote(candidate_smape, production_smape, cfg["promotion"]["min_improvement"])
    if promoted:
        promote(client, name, candidate, production)

    decision = {"candidate_version": candidate, "candidate_smape": round(candidate_smape, 3),
                "production_version_before": production,
                "production_smape": None if production_smape is None else round(production_smape, 3),
                "promoted": promoted, "production_version_now": candidate if promoted else production}
    project_path("reports/promotion_decision.json").write_text(json.dumps(decision, indent=2), newline="\n")
    logger.info("Candidate v%s SMAPE %.2f vs production v%s SMAPE %s -> %s", candidate, candidate_smape,
                production, "n/a" if production_smape is None else f"{production_smape:.2f}",
                "PROMOTED" if promoted else "kept production")


if __name__ == "__main__":
    main()
