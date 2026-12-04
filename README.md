# Retail Sales Forecasting and Inventory Optimization (MLOps Project)

We forecast daily sales for every store and item and turn the forecast into an inventory decision:
reorder point, safety stock and how many units to order. Around the model we built a reproducible,
automated, tested, deployed and monitored system. The full write-up is in [REPORT.md](REPORT.md).

Dataset: Kaggle "Store Item Demand Forecasting Challenge" (2013-2017, 10 stores, 50 items,
913,000 rows: `date, store, item, sales`), used under the competition rules for educational,
non-commercial purposes. The data is versioned with DVC and stored on DagsHub, not in Git.

## Repository structure
```
configs/                 pipeline, model, API and BentoML settings (YAML)
src/data/                ingestion, Pandera validation, sample data generator
src/features/            feature engineering (shared by training and serving)
src/models/              training, tuning, evaluation + quality gate, promotion/rollback
src/inventory/           reorder point / safety stock optimizer
src/api/                 Flask REST API + Prometheus metrics
src/serving/             BentoML model loader and service
src/monitoring/          drift + performance monitor, simulated new batches
feature_store/           Feast feature repo (see feature_store/README.md)
pipelines/airflow/       Airflow Docker setup + DAGs (see pipelines/airflow/README.md)
pipelines/kubeflow/      Kubeflow components, pipeline, submit script (see pipelines/kubeflow/README.md)
docker/                  Dockerfile.api (serving) and Dockerfile.ml (Kubeflow steps)
k8s/                     Kubernetes Deployment and Service for the API
monitoring/              Prometheus config + alert rules, Grafana provisioning + dashboard
tests/                   99 pytest tests (run on generated data, no secrets needed)
dvc.yaml, dvc.lock       DVC pipeline definition and versions
REPORT.md                technical report
```

## 1. Setup
Requirements: Python 3.12, Git, Docker Desktop (with enough free disk space), and minikube +
kubectl for the Kubernetes and Kubeflow parts.

```powershell
git clone https://github.com/ammarhassan6/retail-sales-mlops.git
cd retail-sales-mlops
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

Credentials are never committed. You need a DagsHub account with access to the repository and its token:
```powershell
dvc remote modify origin --local access_key_id <dagshub-token>
dvc remote modify origin --local secret_access_key <dagshub-token>
Copy-Item .env.example .env        # then fill in MLFLOW_TRACKING_URI / USERNAME / PASSWORD
dvc pull                           # downloads the dataset, processed data and model
```

| Environment variable (names only) | Used for |
|---|---|
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | MLflow on DagsHub (local SQLite is used if not set) |
| `FEAST_USAGE=False` | turns off Feast usage telemetry |
| `LOKY_MAX_CPU_COUNT=4` | hides a harmless joblib warning on Windows |
| `KFP_HOST` | Kubeflow API address (default `http://localhost:8888`) |

## 2. Run the ML pipeline
```powershell
dvc repro            # ingest -> validate -> preprocess -> feature_store -> train -> evaluate
python -m pytest     # all tests
ruff check .         # lint
```
Each stage can also be run alone, for example `python -m src.data.validation`. Results end up in
`reports/metrics.json`, the model in `models/`, and every training run in MLflow on DagsHub.

Restore an older data version: `git checkout <commit>` and then `dvc checkout`.

## 3. API (Flask)
```powershell
python -m src.api.app                                   # web page: http://127.0.0.1:8000
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model-info
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" `
  -Body '{"store":1,"item":1,"start_date":"2018-01-01","horizon_days":7,"current_stock":120,"lead_time_days":7}'
```
Example answer (shortened):
```json
{"model_version": "6", "store": 1, "item": 1,
 "forecast": [{"date": "2018-01-01", "predicted_sales": 12.7}, "..."],
 "inventory": {"lead_time_demand": 114.7, "safety_stock": 22.26, "reorder_point": 136.95,
               "current_stock": 120, "should_reorder": true, "recommended_order_quantity": 17}}
```
Bad input (missing fields, wrong types, unknown store/item, horizon over 28 days) returns 400 with a message.

Opening the API address in a browser shows a small page (`src/api/static/`) for trying it: pick a store and
item, enter units on hand and the supplier lead time, and it shows the daily forecast and whether to reorder.
It only calls `/model-info` and `/predict`, like any other client.

## 4. Docker, Prometheus and Grafana
```powershell
Copy-Item monitoring\grafana.env.example monitoring\grafana.env   # set a Grafana admin password
docker compose up -d --build
```
API on port 8000, MLflow UI on 5000, Prometheus on 9090, Grafana on 3000 (dashboard "Retail Sales API").
`docker-compose.dev.yml` adds development settings (debug logs, live reload).

## 5. Feature store (Feast)
```powershell
$env:FEAST_USAGE = "False"
python -m feature_store.materialize       # also part of dvc repro
feast -c feature_store/feature_repo feature-views list
```
The API reads features from the Feast online store when it exists and falls back to the Parquet snapshot otherwise.

## 6. Airflow
```powershell
cd pipelines\airflow
Copy-Item .env.example .env               # admin password + secret key
docker compose up -d --build              # http://localhost:8080
```
- `retail_sales_pipeline`: fetch data from DagsHub, ingest, validate, then trigger Kubeflow
  (`orchestrator=kubeflow`, default) or run the ML steps inside Airflow (`orchestrator=local`).
- `retail_sales_retraining`: weekly drift and performance check, then retrain, compare and promote when needed.

Stop with `docker compose down`.

## 7. Kubeflow Pipelines (minikube)
Setup and commands are in [pipelines/kubeflow/README.md](pipelines/kubeflow/README.md). In short:
```powershell
minikube start -p mlops --driver=docker --cpus=6 --memory=8g
# install KFP 2.18.2, create the dagshub-credentials Secret, build and load docker/Dockerfile.ml
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80   # UI: http://localhost:8888
python -m pipelines.kubeflow.run_pipeline --git-rev main
```

## 8. Monitoring, retraining and rollback
```powershell
python -m src.monitoring.simulate_new_batch --scenario drift   # or: normal
python -m src.monitoring.monitor          # reports/monitoring/drift_report.html + drift_summary.json
python -m src.models.promote              # compare candidate vs production, promote if better
python -m src.models.promote --rollback   # production -> previous version
python -m src.models.promote --rollback --to-version 6
```
The served model is the one with the MLflow alias `production` (registry `retail-sales-forecaster`).

## 9. BentoML
```powershell
python -m src.serving.model_loader       # saves the approved model as a versioned BentoML model
bentoml build
bentoml containerize retail_sales_forecaster:latest
```

## 10. Kubernetes (API)
```powershell
docker build -f docker/Dockerfile.api -t retail-sales-api:latest .
minikube start -p api
minikube -p api image load retail-sales-api:latest
kubectl apply -f k8s/
kubectl get deploy,pods,svc
```
3 replicas with readiness and liveness probes on `/health`. Scale with
`kubectl scale deployment retail-api --replicas=5`.

## 11. Cloud deployment (Azure)
Our AWS account was suspended when its free plan ended, so the instructor approved deploying the same
architecture on Azure with the Azure for Students credit. Everything is in one resource group,
`rg-retail-sales-mlops`, region `uaenorth` (one of the regions our student subscription allows).

| Need (spec name) | Azure service we use |
|---|---|
| Container images (ECR) | Azure Container Registry, Basic |
| API hosting (EC2 / ECS) | Azure Container Apps (express environment): public HTTPS URL, 0 to 2 replicas, each deploy replaces the active revision |
| Data and model storage (S3) | Blob Storage, private and versioned: `raw/` (dataset copy) and `models/<commit>/` |
| Logs (CloudWatch) | Log Analytics workspace (container console logs), 30 days |
| Access (IAM) | managed identity for GitHub Actions (OIDC, only from `main`); the app pulls images with a pull-only registry token (30 days) |

Setup (once). Set a cost alert first (Cost Management > Budgets, or check the credit balance at
microsoftazuresponsorships.com). Then open Cloud Shell (Bash) in the Azure portal and run:
```bash
git clone https://github.com/ammarhassan6/retail-sales-mlops.git
cd retail-sales-mlops
bash infra/azure/setup.sh
```
If the region is refused (student subscriptions only allow some regions), run
`LOCATION=<allowed region> bash infra/azure/setup.sh`. The script prints seven values. Add them in GitHub under
Settings > Secrets and variables > Actions > Variables: `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`,
`AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `ACR_NAME`, `CONTAINER_APP`, `STORAGE_ACCOUNT`.

Deploy: [.github/workflows/deploy.yml](.github/workflows/deploy.yml) runs after CI passes on `main`. It builds the
image, pushes it to the registry with the short commit as tag, archives the model in Blob Storage, creates a
new Container Apps revision and calls `/health`, `/model-info` and `/predict` on the public URL. It can also be
started by hand under Actions > Deploy to Azure > Run workflow.

Rollback: run the same workflow by hand and enter an older image tag (7-character commit). The image is not
rebuilt; a new revision with the older image goes live.

Cleanup after the demo (in Cloud Shell), then delete the seven GitHub variables:
```bash
bash infra/azure/cleanup.sh
```

## 12. Cleanup
```powershell
docker compose down                                   # in the project root and in pipelines\airflow
minikube stop -p mlops ; minikube stop -p api         # or: minikube delete -p <profile>
```
On Azure: `bash infra/azure/cleanup.sh` in Cloud Shell deletes the whole resource group (registry, storage,
logs, container app, identity). Check Cost Management the next day.
