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
tests/                   94 pytest tests (run on generated data, no secrets needed)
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
python -m src.api.app                                   # http://127.0.0.1:8000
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

## 11. AWS
Region `ap-south-1`, everything free-tier sized and tagged `project=retail-sales-mlops`.

| Service | Used for |
|---|---|
| ECR | private repository `retail-sales-api`, the last 3 images are kept |
| EC2 | one `t3.micro` (Amazon Linux 2023 + Docker) running the API on port 80, no SSH (managed with SSM) |
| S3 | private, versioned, encrypted bucket: copy of the raw data (`raw/`) and every deployed model (`models/<commit>/`) |
| CloudWatch | container logs in the log group `/retail-sales-api`, kept 7 days |
| IAM | instance role (pull from ECR, write logs, SSM) and a GitHub Actions role used through OIDC, only from `main` |

Setup (once). First create a $5 budget alert in Billing. Then open AWS CloudShell in the console and run:
```bash
git clone https://github.com/ammarhassan6/retail-sales-mlops.git
cd retail-sales-mlops
bash infra/aws/setup.sh
```
The script prints five values. Add them in GitHub under Settings > Secrets and variables > Actions >
Variables: `AWS_REGION`, `AWS_ROLE_ARN`, `ECR_REPOSITORY`, `EC2_INSTANCE_ID`, `S3_BUCKET`.

Deploy: [.github/workflows/deploy.yml](.github/workflows/deploy.yml) runs after CI passes on `main`. It builds the
image, pushes it to ECR with the short commit as tag, archives the model in S3, restarts the container on
EC2 through SSM and calls `/health`, `/model-info` and `/predict` on the public address. It can also be
started by hand under Actions > Deploy to AWS > Run workflow.

Rollback: run the same workflow by hand and enter an older image tag (7-character commit). The image is
not rebuilt, the instance simply runs the older image again.

Cleanup after the demo (in CloudShell), then delete the five GitHub variables:
```bash
bash infra/aws/cleanup.sh
```

## 12. Cleanup
```powershell
docker compose down                                   # in the project root and in pipelines\airflow
minikube stop -p mlops ; minikube stop -p api         # or: minikube delete -p <profile>
```
On AWS: `bash infra/aws/cleanup.sh` in CloudShell (terminates EC2, deletes the ECR repository, S3 bucket,
log group, IAM roles and OIDC provider). Check the bill the next day.
