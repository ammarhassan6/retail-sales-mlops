"""API + INTEGRATION TESTS for the BentoML service (src/serving/bentoml_service.py).

A tiny model trained on FAKE sample data is saved with model_loader.save_bento_model()
into a TEMPORARY BentoML model store, then the service is called in-process
(no server started) - works on Windows and in GitHub Actions.
"""

import os
import tempfile

# BentoML reads its storage folder (BENTOML_HOME) when it is imported, so this must
# come BEFORE `import bentoml`: the tests never touch the real ~/bentoml model store.
os.environ["BENTOML_HOME"] = tempfile.mkdtemp(prefix="bentoml-test-")

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from src.api.app import create_app  # noqa: E402
from src.data.sample_data import generate_sample_sales  # noqa: E402
from src.features.preprocessing import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET,
    build_features,
    latest_store_item_stats,
)
from src.models.tune import build_model  # noqa: E402
from src.serving.model_loader import save_bento_model  # noqa: E402


@pytest.fixture(scope="module")
def parts():
    sales = generate_sample_sales(n_stores=2, n_items=3, days=400)   # ends 2017-02-03
    sales["date"] = pd.to_datetime(sales["date"])
    features = build_features(sales)
    model = build_model("hist_gradient_boosting", {"max_iter": 50})
    model.fit(features[FEATURE_COLUMNS], features[TARGET])
    return {"model": model, "stats": latest_store_item_stats(sales)}


@pytest.fixture(scope="module")
def bento(parts):
    save_bento_model(parts["model"], parts["stats"],
                     {"model_version": "7", "model_type": "hist_gradient_boosting"}, source="test")
    # Imported after saving: the service looks up "retail-sales-forecaster:latest" on import
    from src.serving.bentoml_service import RetailSalesForecaster
    with TestClient(RetailSalesForecaster.to_asgi()) as client:
        yield client


def valid_body(**changes) -> dict:
    body = {"store": 1, "item": 1, "start_date": "2017-02-04", "horizon_days": 7,
            "current_stock": 120, "lead_time_days": 7}
    body.update(changes)
    return body


def test_health_endpoints(bento):
    for path in ["/healthz", "/livez", "/readyz"]:
        assert bento.get(path).status_code == 200


def test_model_info_shows_version(bento):
    info = bento.post("/model-info", json={}).json()
    assert info["model_version"] == "7"
    assert info["source"] == "test"
    assert info["bentoml_model_tag"].startswith("retail-sales-forecaster:")
    assert info["store_item_count"] == 6


def test_predict_valid_request(bento):
    response = bento.post("/predict", json=valid_body())
    result = response.json()
    assert response.status_code == 200
    assert result["model_version"] == "7"
    assert len(result["forecast"]) == 7
    assert "reorder_point" in result["inventory"]


def test_same_answer_as_flask_api(bento, parts):
    # Both serving paths must give IDENTICAL results (no skew between them)
    artifacts = {"model": parts["model"], "stats": parts["stats"], "metadata": {},
                 "metrics": {"registered_version": "7"}}
    flask_result = create_app(artifacts).test_client().post("/predict", json=valid_body()).get_json()
    bento_result = bento.post("/predict", json=valid_body()).json()
    assert bento_result == flask_result


@pytest.mark.parametrize("changes", [
    {"store": "one"},            # schema: wrong type
    {"store": True},             # schema: bool is not an int
    {"start_date": "2017-13-45"},
    {"horizon_days": 29},        # business rule: max 28 days
    {"lead_time_days": 10, "horizon_days": 7},
    {"current_stock": -5},
])
def test_invalid_input_returns_400(bento, changes):
    assert bento.post("/predict", json=valid_body(**changes)).status_code == 400


def test_missing_field_returns_400(bento):
    body = valid_body()
    del body["store"]
    assert bento.post("/predict", json=body).status_code == 400


def test_loader_picks_the_approved_alias(tmp_path, monkeypatch, parts):
    """Registry with 2 versions, alias "production" on version 1 -> the loader must
    return version 1 (the APPROVED one), not simply the newest version 2."""
    import mlflow

    from src.serving.model_loader import load_from_mlflow

    monkeypatch.chdir(tmp_path)  # MLflow writes its ./mlruns artifacts here, not into the repo
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("bento-test")
    for model_type in ["first", "second"]:
        with mlflow.start_run():
            mlflow.set_tags({"model_type": model_type, "git_commit": "abc1234"})
            mlflow.sklearn.log_model(parts["model"], artifact_path="model", registered_model_name="test-model")
    mlflow.MlflowClient().set_registered_model_alias("test-model", "production", "1")

    cfg = {"mlflow": {"experiment_name": "bento-test", "registered_model_name": "test-model",
                      "local_tracking_uri": "unused"}}
    model, metadata = load_from_mlflow(cfg, "production")

    assert metadata["model_version"] == "1"
    assert metadata["mlflow_alias"] == "production"
    assert metadata["model_type"] == "first"
    assert hasattr(model, "predict")   # a real scikit-learn model came back


def test_unknown_store_item_returns_400(bento):
    response = bento.post("/predict", json=valid_body(store=99))
    assert response.status_code == 400
    assert "unknown store/item" in response.text
