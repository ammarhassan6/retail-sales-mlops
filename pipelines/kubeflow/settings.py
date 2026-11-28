"""Shared Kubeflow settings (used by the components, the pipeline and the submit script)."""

import os

# Image every pipeline step runs in (built from docker/Dockerfile.ml and loaded into minikube)
IMAGE = "retail-ml:kfp"

# Public GitHub repo: steps fetch the dataset version that belongs to a git commit (`dvc get`)
REPO_URL = "https://github.com/ammarhassan6/retail-sales-mlops"

# Kubernetes Secret with the DagsHub credentials (created once with kubectl, never in git)
SECRET_NAME = "dagshub-credentials"
SECRET_KEYS = ["MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD",
               "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]

# KFP API: reached through `kubectl port-forward svc/ml-pipeline-ui -n kubeflow 8888:80`
KFP_HOST = os.environ.get("KFP_HOST", "http://localhost:8888")
