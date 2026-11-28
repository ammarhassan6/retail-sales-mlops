"""Create a NEW batch of sales data for the 90 days after our dataset ends.

We have no real 2018 data, so we simulate it (the spec allows "a controlled test
scenario or simulated drift event"):
  * scenario "normal": the same quarter of last year, moved one year forward, +5% growth
  * scenario "drift" : like normal, but half of the items get a +60% demand surge
                       (e.g. a competitor closed or a viral product)

Run:  python -m src.monitoring.simulate_new_batch --scenario drift
"""

import argparse

import pandas as pd

from src.data.ingestion import load_raw_data
from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger(__name__)

GROWTH = 1.05        # normal year-over-year growth
SURGE = 1.60         # demand surge in the drift scenario
ONE_YEAR = pd.Timedelta(days=364)   # 52 weeks: keeps the weekday (Mon -> Mon) and avoids leap-day duplicates


def make_new_batch(sales: pd.DataFrame, scenario: str, days: int = 90) -> pd.DataFrame:
    if scenario not in {"normal", "drift"}:
        raise ValueError("scenario must be 'normal' or 'drift'")
    first_new_day = sales["date"].max() + pd.Timedelta(days=1)
    same_period_last_year = first_new_day - ONE_YEAR
    base = sales[(sales["date"] >= same_period_last_year)
                 & (sales["date"] < same_period_last_year + pd.Timedelta(days=days))]

    batch = base.assign(date=base["date"] + ONE_YEAR)
    factor = pd.Series(GROWTH, index=batch.index)
    if scenario == "drift":
        surge_items = batch["item"] <= batch["item"].max() / 2      # first half of the items
        factor[surge_items] = GROWTH * SURGE
    batch["sales"] = (batch["sales"] * factor).round().astype(int)
    return batch[["date", "store", "item", "sales"]].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["normal", "drift"], default="drift")
    args = parser.parse_args()

    cfg = load_config()
    sales = load_raw_data(project_path(cfg["data"]["raw_path"]))
    batch = make_new_batch(sales, args.scenario)

    out = project_path(cfg["monitoring"]["new_batch_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    batch.assign(date=batch["date"].dt.strftime("%Y-%m-%d")).to_csv(out, index=False)
    logger.info("New '%s' batch: %d rows, %s to %s -> %s", args.scenario, len(batch),
                batch["date"].min().date(), batch["date"].max().date(), out)


if __name__ == "__main__":
    main()
