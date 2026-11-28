# Kubeflow Pipelines

Pipeline `retail-sales-training` ([pipeline_definition.py](pipeline_definition.py)):

```
A: features + split ──train/val──► B: tune + train ──model, run_id──► C: evaluate + quality gate
        │                                                                     │
        └──────────────────────────── test ───────────────────────────────────┘
                                                            if gate_passed == "true"
                                                                      ▼
                                                           D: register in MLflow
```

| Step | Pod runs | Inputs | Outputs |
|---|---|---|---|
| A `prepare_data` | `dvc get` raw data for `git_rev` → validate → features → time split | `git_rev` | train, val, test (Dataset), data_version |
| B `train_model` | grid search, every run logged to MLflow (DagsHub) | train, val, git_rev, data_version | model (Model), run_id |
| C `evaluate_model` | test metrics, baseline, quality gate, logged to the same MLflow run | model, test, run_id | gate_passed, test_smape |
| D `register_model` | MLflow Model Registry, alias `candidate` (only if C passed) | run_id | version |

Every step is a pod from `docker/Dockerfile.ml` (no data, no secrets inside). Credentials come from the
Kubernetes Secret `dagshub-credentials`. The same training/evaluation code as the DVC pipeline is used
(`train_and_select()`, `evaluate_on_test()`).

## Setup (once)
```bash
minikube start -p mlops --driver=docker --cpus=6 --memory=8g --disk-size=40g
export PIPELINE_VERSION=2.18.2
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$PIPELINE_VERSION"
kubectl wait --for condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=$PIPELINE_VERSION"
kubectl get pods -n kubeflow                     # wait until all Running

# credentials (values from your local .env - never committed)
kubectl create secret generic dagshub-credentials -n kubeflow \
  --from-literal=MLFLOW_TRACKING_URI=... --from-literal=MLFLOW_TRACKING_USERNAME=... \
  --from-literal=MLFLOW_TRACKING_PASSWORD=<token> \
  --from-literal=AWS_ACCESS_KEY_ID=<token> --from-literal=AWS_SECRET_ACCESS_KEY=<token>

docker build -f docker/Dockerfile.ml -t retail-ml:kfp .
minikube -p mlops image load retail-ml:kfp
```

## Run
```bash
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80     # UI: http://localhost:8888 (keep open)
python -m pipelines.kubeflow.pipeline_definition                 # compile -> compiled_pipeline.yaml
python -m pipelines.kubeflow.run_pipeline --git-rev main         # submit (add --wait to block)
```
From Airflow: DAG `retail_sales_pipeline` with `orchestrator = kubeflow` (default) runs
`fetch_raw_data → ingest → validate → trigger_kubeflow` (Airflow reaches the API via `host.docker.internal:8888`).

## Stop
```bash
minikube stop -p mlops          # keeps everything, frees RAM
minikube delete -p mlops        # removes the cluster completely
```
