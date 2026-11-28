"""Add the new batch to the raw dataset -> a NEW DATA VERSION for retraining.

The batch is validated first; rows that already exist (same date/store/item) are
replaced, so running this twice does not duplicate data. Afterwards the retraining
DAG runs `dvc add data/raw/train.csv` (new data version) and `dvc repro`.

Run:  python -m src.monitoring.append_batch
"""

import sys

import pandas as pd

from src.data.ingestion import load_raw_data
from src.data.validation import validate_sales
from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def append(history: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([history, batch], ignore_index=True)
    combined = combined.drop_duplicates(subset=["date", "store", "item"], keep="last")
    return combined.sort_values(["date", "store", "item"]).reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    raw_path = project_path(cfg["data"]["raw_path"])
    batch = load_raw_data(project_path(cfg["monitoring"]["new_batch_path"]))
    passed, errors = validate_sales(batch)
    if not passed:
        logger.error("New batch failed validation, not appended: %s", errors)
        sys.exit(1)

    history = load_raw_data(raw_path)
    combined = append(history, batch)
    combined.assign(date=combined["date"].dt.strftime("%Y-%m-%d")).to_csv(raw_path, index=False)
    logger.info("Raw data: %d -> %d rows (until %s)", len(history), len(combined), combined["date"].max().date())


if __name__ == "__main__":
    main()
