"""MONITORING + PROMOTION TESTS: simulated batches, drift detection, retraining
decision, appending data, and the promote/rollback alias logic (no MLflow server needed)."""

import pandas as pd
import pytest

from src.models.promote import promote, rollback, should_promote
from src.monitoring.append_batch import append
from src.monitoring.monitor import decide_retraining, detect_drift, features_for_batch, same_period_last_year
from src.monitoring.simulate_new_batch import make_new_batch
from src.utils.config import load_config

MONITORING_CFG = load_config()["monitoring"]


# ---------- simulated new batch ----------

def test_new_batch_starts_after_the_data_and_has_90_days(sample_sales):
    batch = make_new_batch(sample_sales, "normal")
    assert batch["date"].min() == sample_sales["date"].max() + pd.Timedelta(days=1)
    assert batch["date"].nunique() == 90


def test_drift_scenario_raises_sales_of_half_the_items(sample_sales):
    normal = make_new_batch(sample_sales, "normal")
    drift = make_new_batch(sample_sales, "drift")
    surge = drift["item"] <= drift["item"].max() / 2
    assert drift.loc[surge, "sales"].sum() > 1.4 * normal.loc[surge, "sales"].sum()
    assert drift.loc[~surge, "sales"].sum() == normal.loc[~surge, "sales"].sum()


# ---------- drift detection ----------

def drift_result(sample_sales, scenario, tmp_path):
    batch = make_new_batch(sample_sales, scenario)
    current = features_for_batch(sample_sales, batch)
    reference = same_period_last_year(sample_sales, batch)
    return detect_drift(reference, current, MONITORING_CFG, tmp_path / "report.html")


def test_drift_scenario_is_detected(sample_sales, tmp_path):
    result = drift_result(sample_sales, "drift", tmp_path)
    assert result["dataset_drift"]
    assert (tmp_path / "report.html").exists()          # Evidently HTML report written


def test_drift_scenario_scores_much_higher_than_normal(sample_sales, tmp_path):
    # (the fake sample data has a strong yearly trend, so we compare scores instead of
    #  expecting zero drift for "normal"; on the real data "normal" is not flagged)
    normal = drift_result(sample_sales, "normal", tmp_path)["columns"]
    drift = drift_result(sample_sales, "drift", tmp_path)["columns"]
    assert drift["sales"]["score"] > 2 * normal["sales"]["score"]


def test_retraining_decision():
    no_drift = {"dataset_drift": False, "drifted_share": 0.0}
    drift = {"dataset_drift": True, "drifted_share": 1.0}
    assert decide_retraining(no_drift, production_smape=12.0, max_smape=20.0) == (False, [])
    assert decide_retraining(drift, production_smape=12.0, max_smape=20.0)[0]
    assert decide_retraining(no_drift, production_smape=25.0, max_smape=20.0)[0]   # performance trigger


# ---------- new data version ----------

def test_append_replaces_existing_rows_instead_of_duplicating(sample_sales):
    batch = make_new_batch(sample_sales, "normal")
    once = append(sample_sales, batch)
    twice = append(once, batch)
    assert len(once) == len(sample_sales) + len(batch)
    assert len(twice) == len(once)


# ---------- promotion / rollback ----------

def test_promotion_rule():
    assert should_promote(11.0, production_smape=None, min_improvement=0.0)   # nothing in production yet
    assert should_promote(11.0, production_smape=12.0, min_improvement=0.5)
    assert not should_promote(11.8, production_smape=12.0, min_improvement=0.5)
    assert not should_promote(13.0, production_smape=12.0, min_improvement=0.0)


class FakeRegistry:
    """Minimal stand-in for MlflowClient's alias functions."""

    def __init__(self, aliases):
        self.aliases = dict(aliases)

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = version

    def delete_registered_model_alias(self, name, alias):
        self.aliases.pop(alias, None)

    def get_model_version_by_alias(self, name, alias):
        from mlflow.exceptions import MlflowException
        if alias not in self.aliases:
            raise MlflowException("alias not found")
        return type("Version", (), {"version": self.aliases[alias]})()


def test_promote_then_rollback():
    registry = FakeRegistry({"production": "3", "candidate": "4"})
    promote(registry, "m", new_version="4", old_version="3")
    assert registry.aliases == {"production": "4", "previous": "3"}

    rollback(registry, "m")
    assert registry.aliases["production"] == "3"
    assert registry.aliases["previous"] == "4"


def test_rollback_to_a_specific_version():
    registry = FakeRegistry({"production": "8", "previous": "7"})
    rollback(registry, "m", to_version="6")
    assert registry.aliases["production"] == "6"
    assert registry.aliases["previous"] == "8"


def test_rollback_without_previous_fails():
    with pytest.raises(RuntimeError):
        rollback(FakeRegistry({"production": "1"}), "m")
