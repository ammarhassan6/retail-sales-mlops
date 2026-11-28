"""Prometheus metrics for the Flask API (spec 3.12).

Prometheus "scrapes" (downloads) GET /metrics every few seconds and stores the
numbers over time; Grafana draws them and alerts on them.

Metrics:
  api_requests_total{method, endpoint, status}   -> request count + error rate
  api_request_latency_seconds{endpoint}          -> latency (histogram -> p95)
  api_predictions_total{model_version}           -> which model version served each prediction
  api_invalid_requests_total{endpoint}           -> rejected inputs (data-quality failures)
  api_model_loaded                                -> 1 = healthy, 0 = model missing
  api_predicted_daily_sales                       -> distribution of predictions (spot drift by eye)

The metrics live in the memory of ONE process, so gunicorn runs 1 worker with
threads (see docker/Dockerfile.api). More capacity = more containers/pods.

Used by src/api/app.py - there is nothing to run directly.
"""

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter(
    "api_requests_total",
    "HTTP requests handled by the API",
    ["method", "endpoint", "status"],
)

LATENCY = Histogram(
    "api_request_latency_seconds",
    "Time to handle a request, in seconds",
    ["endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5],
)

PREDICTIONS = Counter(
    "api_predictions_total",
    "Successful predictions, by model registry version",
    ["model_version"],
)

INVALID_REQUESTS = Counter(
    "api_invalid_requests_total",
    "Requests rejected by input validation (HTTP 400)",
    ["endpoint"],
)

MODEL_LOADED = Gauge(
    "api_model_loaded",
    "1 if the model is loaded and the API can predict, 0 otherwise",
)

PREDICTED_SALES = Histogram(
    "api_predicted_daily_sales",
    "Predicted daily sales values returned to clients",
    buckets=[5, 10, 20, 30, 40, 60, 80, 100, 150],
)
