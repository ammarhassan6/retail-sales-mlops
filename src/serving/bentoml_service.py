"""BentoML service - the SECOND serving path next to the Flask API (spec 12.2).

The Flask API (src/api/app.py) stays the main API. This service packages the same
model as a versioned BentoML "Bento" and REUSES the Flask API's code, so both paths
give identical answers:
  validate_predict_request()  -> same input rules
  get_history_features()      -> same feature lookup
  make_prediction()           -> same features, model call and inventory decision

Endpoints:
  POST /predict      same JSON body as the Flask API
  POST /model-info   registry version + metadata of the packaged model
  GET  /healthz /livez /readyz /metrics   added by BentoML automatically

Before serving, save the approved model:  python -m src.serving.model_loader
Run locally (Linux/macOS/Docker):  bentoml serve src.serving.bentoml_service:RetailSalesForecaster
Build the versioned Bento:         bentoml build              (reads bentofile.yaml)
Docker image:                      bentoml containerize retail_sales_forecaster:latest
"""

import bentoml
from bentoml.exceptions import InvalidArgument
from pydantic import StrictFloat, StrictInt

from src.api.app import get_history_features, make_prediction
from src.api.validation import validate_predict_request
from src.utils.config import load_config

BENTO_CFG = load_config("bento_config.yaml")
API_CFG = load_config("api_config.yaml")
INVENTORY_CFG = load_config()["inventory"]


@bentoml.service(name="retail_sales_forecaster", traffic={"timeout": 30})
class RetailSalesForecaster:
    # The model this service needs. `bentoml build` copies exactly this model
    # version into the Bento, so the serving artifact is self-contained.
    bento_model = bentoml.models.BentoModel(f"{BENTO_CFG['bentoml_model_name']}:latest")

    def __init__(self):
        # When the service starts, BentoML has already replaced the BentoModel
        # placeholder above with the real stored model (tag, metadata, custom objects)
        stored = self.bento_model
        self.model_tag = str(stored.tag)
        self.metadata = dict(stored.info.metadata)
        # Same dictionary shape as the Flask API's load_artifacts(), so its functions work here
        self.artifacts = {
            "model": bentoml.sklearn.load_model(stored),
            "stats": stored.custom_objects["stats"],
            "metrics": {"registered_version": self.metadata["model_version"]},
        }

    @bentoml.api
    def predict(
        self,
        store: StrictInt,               # Strict: "5" or true are rejected, not converted
        item: StrictInt,
        start_date: str,
        current_stock: StrictInt | StrictFloat,
        horizon_days: StrictInt | None = None,
        lead_time_days: StrictInt | None = None,
    ) -> dict:
        body = {"store": store, "item": item, "start_date": start_date, "current_stock": current_stock}
        # Leave optional fields out, so the same defaults as the Flask API are used
        if horizon_days is not None:
            body["horizon_days"] = horizon_days
        if lead_time_days is not None:
            body["lead_time_days"] = lead_time_days

        params, error = validate_predict_request(
            body,
            default_horizon_days=API_CFG["default_horizon_days"],
            max_horizon_days=API_CFG["max_horizon_days"],
            default_lead_time_days=INVENTORY_CFG["default_lead_time_days"],
        )
        if error:
            raise InvalidArgument(error)            # -> HTTP 400
        history = get_history_features(self.artifacts, params["store"], params["item"])
        if history.empty:
            raise InvalidArgument(f"unknown store/item combination: {params['store']}/{params['item']}")

        return make_prediction(params, history, self.artifacts, INVENTORY_CFG["service_level"])

    @bentoml.api(route="/model-info")
    def model_info(self) -> dict:
        info = {"bentoml_model_tag": self.model_tag, "store_item_count": len(self.artifacts["stats"])}
        info.update(self.metadata)
        return info
