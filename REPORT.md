# Retail Sales Forecasting and Inventory Optimization: An End-to-End MLOps System

MLOps Course Project, Semester 7

Team: Ammar Hassan (Person A, data, ML and pipelines) and Zohaib Shahid (Person B, serving, cloud and reliability)

Repository: github.com/ammarhassan6/retail-sales-mlops
DagsHub (DVC storage and MLflow): dagshub.com/ammarhassan6/retail-sales-mlops

---

## 1. Problem and Objective

Retail stores lose money in two ways when they guess demand badly. If they order too little, shelves go empty and customers leave. If they order too much, cash is stuck in stock that does not sell. Our goal was to forecast daily sales for every store and item, and then turn that forecast into a concrete ordering decision: should the store reorder now, and how many units?

The model itself is only one part of the project. Most of the work went into the system around it: versioned data, tracked experiments, automated pipelines, tests that block bad changes, a containerised API, orchestration with Airflow and Kubeflow, monitoring, and a retraining loop that only promotes a new model when it is actually better.

## 2. Dataset

We used the Kaggle "Store Item Demand Forecasting Challenge" dataset. It contains five years of daily sales (2013-01-01 to 2017-12-31) for 10 stores and 50 items, which gives 913,000 rows with four columns: date, store, item and sales.

We chose it because it is clean, public and large enough to be realistic, while still being simple enough to explain every column. Its main weakness is that it has no prices, promotions or holidays, so the model can only learn from the sales history and the calendar.

Licensing: the data is provided under the Kaggle competition rules for non-commercial, educational use. The raw CSV is not stored in Git. It is versioned with DVC and kept on DagsHub storage.

## 3. System Architecture

![Architecture](docs/report_images/architecture.png)

Figure 1. Overall architecture of the system.

![Workflow](docs/report_images/workflow.png)

Figure 2. End-to-end workflow, from a code change to monitoring and rollback.

| Area | Tools |
|---|---|
| Code and collaboration | Git, GitHub (branch protection, pull requests) |
| Data versioning | DVC with DagsHub as remote storage |
| Data validation | Pandera |
| Experiment tracking and registry | MLflow on DagsHub |
| Feature store | Feast (Parquet offline store, SQLite online store) |
| Orchestration | Apache Airflow 2.10 (Docker Compose), Kubeflow Pipelines 2.18 (minikube) |
| Testing and CI | pytest (94 tests), ruff, bandit, pip-audit, Trivy, GitHub Actions |
| Serving | Flask + gunicorn, BentoML, Docker, Docker Compose |
| Orchestration of the API | Kubernetes (minikube) |
| Cloud | AWS (ECR, EC2, S3, CloudWatch, IAM) |
| Monitoring | Prometheus, Grafana, Evidently |

The code is split into small modules under `src/` (data, features, models, inventory, monitoring, api, serving). Every pipeline step is a module that can be run on its own with `python -m`, and all settings live in `configs/*.yaml`, so nothing important is hard-coded.

## 4. Data Pipeline

The pipeline has five stages, defined in `dvc.yaml`, plus a feature store stage:

ingest → validate → preprocess → feature_store → train → evaluate

Ingestion reads the raw CSV (from disk or S3), parses dates and writes Parquet.

Validation uses a Pandera schema. Every row must have the four expected columns with the right types, no missing values, store and item ids of at least 1, sales that are not negative, and only one row per date, store and item. If any rule fails, the script writes a report and exits with code 1, so DVC, Airflow and CI all stop at that point. We tested this by injecting a single negative sales value.

![Validation failure](docs/report_images/validation_failed.png)

Figure 3. One negative sales value is enough to stop the pipeline.

Feature engineering creates calendar features (day of week, month, year, day of month, week of year, weekend flag) and three history features per store and item: the mean of the previous 7 days, the mean of the previous 28 days and the standard deviation of the previous 28 days. The rolling windows are shifted by one day, so a feature for day D only uses days before D. Without this shift the model would partly see the value it is supposed to predict.

The split is done by date rather than randomly. The last 90 days are the test set, the 90 days before that are the validation set, and everything older is used for training. A random split would leak future information into training and give scores that look better than they really are.

## 5. Model Training, Tuning and Evaluation

We compared three model families with a small grid search (7 runs in total): Ridge regression as a simple linear model, Random Forest, and scikit-learn's HistGradientBoostingRegressor. Every run is logged to MLflow with its parameters, metrics, training time, git commit and data version.

The main metric is SMAPE (symmetric mean absolute percentage error). It was the official metric of the Kaggle competition and, unlike MAPE, it still works when sales are zero. We also report MAE and RMSE. As a baseline we use the simplest sensible forecast: the average of the last seven days.

| Model | Best validation SMAPE (%) |
|---|---|
| Ridge | 12.87 |
| Random Forest | 11.32 |
| HistGradientBoosting (learning rate 0.1, 400 iterations) | 11.07 |

The gradient boosting model was selected and then evaluated once on the untouched test set:

| | SMAPE (%) | MAE (units/day) | RMSE |
|---|---|---|---|
| Selected model | 12.43 | 5.90 | 7.64 |
| Naive 7-day baseline | 17.17 | 8.64 | 11.37 |

The model reduces the error by about 28% compared to the baseline.

![MLflow runs](docs/report_images/mlflow_runs.png)

Figure 4. All candidate runs in MLflow, sorted by validation SMAPE.

![MLflow run detail](docs/report_images/mlflow_run_detail.png)

Figure 5. Parameters and metrics of the selected run, including test and baseline metrics.

![Prediction plot](docs/report_images/mlflow_plot.png)

Figure 6. Actual and predicted sales for store 1, item 1 over the test period, saved as an MLflow artifact.

Quality gate: a model is only accepted if its test SMAPE is at most 20% and it beats the baseline. Both values are in `pipeline_config.yaml`. If the gate fails, `evaluate.py` exits with code 1 and the model is not registered. To check that the gate really blocks a model, we temporarily lowered the limit to 1%.

![Quality gate failure](docs/report_images/quality_gate_failed.png)

Figure 7. With the limit set to 1% the gate fails and the model is not registered.

If the gate passes, the model is registered in the MLflow Model Registry with the alias candidate. Becoming the production model is a separate step, described in section 13.

![Registry](docs/report_images/registry_candidate.png)

Figure 8. First registered version with the alias candidate.

## 6. Inventory Optimization

The forecast is turned into an order decision with the reorder point formula used in supply chain management:

- lead time demand = sum of the forecasted sales during the supplier lead time
- safety stock = z × (daily standard deviation) × √(lead time in days)
- reorder point = lead time demand + safety stock
- order quantity = reorder point − current stock (never below zero)

z is 1.645 for a 95% service level, which means the store should run out of stock in only about 5% of order cycles. The daily standard deviation is the sales_std_28d feature, so items with jumpy sales automatically get more safety stock. This logic is in `src/inventory/optimizer.py` and is used by both the Flask and BentoML APIs.

For store 1, item 1, with 120 units in stock and a 7-day lead time, the API returns a lead time demand of 114.7, a safety stock of 22.26 and a reorder point of 136.95. Since 120 is below 136.95, it recommends reordering 17 units.

![API prediction](docs/report_images/api_predict.png)

Figure 9. Seven-day forecast and inventory recommendation returned by the API.

## 7. Version Control, DVC and DagsHub

We worked with feature branches and pull requests. The main branch is protected: every change needs a pull request, one approval from the other team member, and four passing CI checks. The branch also has to be up to date with main before merging, so code is always tested together with the latest version of main.

![Pull request review](docs/report_images/pr_review.png)

Figure 10. The first pull request, reviewed and merged by the other team member.

![Branch protection](docs/report_images/branch_protection.png)

Figure 11. Required status checks on the main branch.

DVC tracks the raw dataset, the processed data and the model. Git only stores small pointer files (train.csv.dvc and dvc.lock) that contain MD5 hashes. The actual files are pushed to DagsHub storage. `dvc repro` reruns only the stages whose inputs changed.

![DVC repro](docs/report_images/dvc_repro.png)

Figure 12. Running the pipeline through DVC.

![DagsHub](docs/report_images/dagshub_repo.png)

Figure 13. The DagsHub repository connected to GitHub, holding the DVC data and MLflow experiments.

Every MLflow run stores the MD5 hash of the dataset it was trained on (data_version_md5) and the git commit. Because DVC uses the same MD5 hash for a file, any model can be traced back to its exact code and data. To test this, we trained once on a reduced dataset (only 2015-2017), which gave a different hash and a test SMAPE of 12.48% against 12.43% for the full data. We kept the full dataset and reverted the experiment with `git revert`, so the history of both data versions is preserved.

![Data versions](docs/report_images/data_versions.png)

Figure 14. MLflow runs on two different data versions (10b8d25d... for 2015-2017, 9566c396... for the full dataset).

Merge conflicts: we had two real conflicts. The first was in requirements.txt, when the Docker pull request moved the shared library versions into a separate requirements-api.txt while the Feast branch added new libraries at the same place. We kept the new structure, kept the Feast lines and removed a duplicated Flask line. The second was a conflict in dvc.lock between the Airflow branch and a .dvcignore fix. Since dvc.lock is generated by DVC, we did not merge the hashes by hand. We took one side and ran `dvc commit -f`, which recalculates all hashes from the actual files.

![Merge conflict](docs/report_images/merge_conflict_file.png)

Figure 15. The requirements.txt conflict before resolving it.

## 8. Experiment Tracking and Model Registry

MLflow runs on DagsHub, so both team members and the TA can see the same experiments. Credentials are read from a local .env file that is never committed. Each run records the model type, hyperparameters, training size and feature list, validation and test metrics, the baseline metrics, training duration, the prediction plot, and three version tags: git_commit, data_version_md5 and feature_repo_version.

![MLflow on DagsHub](docs/report_images/dagshub_mlflow.png)

Figure 16. Experiments on the DagsHub MLflow server.

![MLflow tags](docs/report_images/mlflow_tags.png)

Figure 17. Version tags stored with a run.

The registry uses three aliases:

- candidate: the model passed the quality gate
- production: the approved model that should be served
- previous: the model that was in production before the last promotion, kept for rollback

## 9. Feature Store (Feast)

Feast sits between feature engineering and training/serving. The entities are store and item, and the feature view store_item_sales_stats holds the three history features with a time-to-live of 30 days. The offline store is a Parquet file with one row per store, item and day. The online store is a SQLite database that only holds the latest values, which the API reads at prediction time.

The feature table is built with the same function as the training features. After materialising, `feature_store/materialize.py` checks 500 random rows of point-in-time features and all online values against the pipeline output. If anything differs, it exits with code 1. Both checks returned MATCH.

![Feast CLI](docs/report_images/feast_cli.png)

Figure 18. Registered feature view and entities.

![Feast tests](docs/report_images/feast_tests.png)

Figure 19. Feature store tests: schema, entity keys, timestamps, freshness, nulls and online/offline retrieval.

The API asks the Feast online store first. If Feast is not installed (as in the slim Docker image) or the online store is not available, it falls back to a Parquet snapshot made by the same pipeline. A test confirms that both paths give exactly the same prediction.

![API with Feast](docs/report_images/api_feast.png)

Figure 20. /model-info reports that features come from the Feast online store.

## 10. Orchestration: Airflow and Kubeflow

Airflow runs in Docker Compose with a LocalExecutor and Postgres. The DAG retail_sales_pipeline runs weekly and can also be triggered by hand:

fetch_raw_data → ingest → validate → choose_orchestrator → trigger_kubeflow (or the local branch: preprocess → feature_store → train → evaluate → report)

fetch_raw_data downloads the dataset from DagsHub with `dvc pull`. Each following task runs one DVC stage, so Airflow handles scheduling, ordering, retries and logs, while DVC still tracks versions. Tasks retry twice, except validate and evaluate: bad data or a weak model will not improve by retrying.

One problem took some time. Airflow 2.x needs SQLAlchemy below 2.0, while our MLflow needs 2.0.40. We solved it by giving the project its own virtual environment inside the Airflow image. The first run then failed because DVC calls plain `python`, which still pointed to Airflow's Python. Adding the project environment to the PATH of every task fixed it.

![Airflow DAG](docs/report_images/airflow_dag.png)

Figure 21. A full run of the pipeline in Airflow (local branch).

![Airflow code](docs/report_images/airflow_code.png)

Figure 22. Retry settings in the DAG definition.

Kubeflow Pipelines 2.18.2 runs on a local minikube cluster (6 CPUs, 8 GB). We installed only the Pipelines component instead of the full Kubeflow platform, which would need far more memory. The pipeline has four steps, each running as a pod from our own image (docker/Dockerfile.ml, no data or secrets inside):

1. prepare_data: downloads the dataset for a given git commit with `dvc get`, validates it, builds features and splits the data
2. train_model: the same grid search as before, logged to MLflow
3. evaluate_model: test metrics and quality gate, outputs gate_passed
4. register_model: only runs if gate_passed is true

Outputs such as train, val, test and model are stored by Kubeflow and passed to the next step as inputs. Credentials come from a Kubernetes Secret as environment variables.

![Kubeflow graph](docs/report_images/kfp_graph.png)

Figure 23. The Kubeflow run graph with the artifacts passed between steps.

![Kubeflow inputs and outputs](docs/report_images/kfp_io.png)

Figure 24. Inputs and outputs of the training step.

![Kubeflow logs](docs/report_images/kfp_logs.png)

Figure 25. The evaluation step passes the quality gate with the same 12.43% SMAPE as the DVC and Airflow runs.

The two tools are connected. After validation, Airflow's choose_orchestrator task picks the Kubeflow branch by default. trigger_kubeflow submits the compiled pipeline for the current git commit and waits until it finishes, so one Airflow trigger runs the whole process.

![Airflow triggers Kubeflow](docs/report_images/airflow_triggers_kfp.png)

Figure 26. Airflow validates the data and then triggers Kubeflow. The local branch is skipped.

![Kubeflow run from Airflow](docs/report_images/kfp_from_airflow.png)

Figure 27. The Kubeflow run started by Airflow, named after the git commit.

## 11. Testing and CI/CD

There are 94 tests in total:

| Type | What is tested |
|---|---|
| Data tests | valid data passes; negative sales, missing values, duplicates, extra columns and wrong types fail |
| Unit tests | calendar features, no leakage in rolling features, time split, inventory formulas |
| Model tests | prediction shape, model beats the baseline, quality gate logic |
| API tests | valid requests, malformed JSON, wrong types, unknown store/item, too long horizon, 404/405/500/503 |
| Integration tests | validation, features, training, prediction and inventory together; training/serving feature consistency |
| Regression test | the last evaluation report must still be within the quality limit |
| Feature store, Kubeflow, monitoring and BentoML tests | see sections 9, 10, 12 and 13 |

The tests run on a small generated dataset, so CI does not need the real data or any credentials.

![Tests](docs/report_images/tests_lint.png)

Figure 28. Tests and the ruff linter passing locally (an early run with 23 tests).

GitHub Actions runs on every pull request and every push to main. Lint, tests and security scans run in parallel. Docker build, smoke test and Trivy only run after these pass. bandit checks our own code, pip-audit checks the libraries that go into the image, and Trivy scans the final image for vulnerabilities that have a fix. The DagsHub token used to pull the model in CI is stored as a GitHub secret. A later pull request added a fifth job for BentoML.

![GitHub secret](docs/report_images/github_secret.png)

Figure 29. The DagsHub token stored as a repository secret.

![Pull request blocked](docs/report_images/pr_blocked.png)

Figure 30. All checks pass, but merging is still blocked until a team member approves.

[ADD SCREENSHOT (Person B): a CI run with all jobs green]

[ADD SCREENSHOT (Person B): a deliberately failing pull request where merging is blocked by a red check]

Dependabot reported 61 vulnerability alerts. Almost all of them come from libraries pinned by MLflow 2.22, which we only use for training and not inside the served image. Upgrading to MLflow 3 would be a breaking change. We decided to block on what ships (the API image) and to document the rest instead of upgrading blindly. One pyarrow advisory affects only C++ code paths that the Python bindings do not use, so it is listed as a documented exception.

![Dependabot](docs/report_images/dependabot.png)

Figure 31. Dependabot alerts, mostly from MLflow's pinned dependencies.

## 12. Serving: Flask API, Docker and BentoML

The Flask API (src/api/app.py) has three endpoints:

- GET /health returns 200 when the model is loaded and 503 when it is not, which Kubernetes uses as a readiness signal
- GET /model-info returns the model type, registry version, metrics, git commit, data version and feature source
- POST /predict takes store, item, start date, horizon, current stock and lead time, and returns the daily forecast and the inventory recommendation

Every field is validated. Bad input returns 400 with a clear message, and unexpected errors return a generic 500 without a stack trace. The full error is only written to the server log. The request size is limited to 10 KB.

The API image uses python:3.12-slim, only the serving libraries, a non-root user, a HEALTHCHECK on /health and gunicorn as the production server. Docker Compose starts the API together with the MLflow UI, Prometheus and Grafana. A separate dev compose file keeps development settings apart from production.

[ADD SCREENSHOT (Person B): docker ps showing the API container as healthy]

[ADD SCREENSHOT (Person B): docker compose ps with api, mlflow, prometheus and grafana]

BentoML is the second serving path required by the addendum. The model loader stores the approved model, the feature snapshot and its metadata as one versioned BentoML model. The service reuses the Flask validation, feature and inventory code, and a test checks that BentoML and Flask return exactly the same forecast. The Bento is built and containerised in CI and smoke tested.

[ADD SCREENSHOT (Person B): bentoml build output and the BentoML container answering /predict]

## 13. Kubernetes

The API runs on a separate minikube profile as a Deployment with 3 replicas and a NodePort Service. The readiness probe uses /health, so a pod only receives traffic once the model is loaded. The liveness probe restarts a container that stops responding. Each container has CPU and memory requests and limits and runs as a non-root user. Rolling updates replace one pod at a time without reducing capacity.

In the demo, requests were spread over the three pods, the Deployment was scaled to 5 replicas, a deleted pod was replaced within a few seconds, and a killed container was restarted by Kubernetes.

[ADD SCREENSHOT (Person B): kubectl get deploy,pods,svc with 3/3 ready]

[ADD SCREENSHOT (Person B): pod deleted and replaced, and container restart count]

Limitations: minikube is a single node, so losing that node stops everything. Scaling is manual (a HorizontalPodAutoscaler would need metrics-server). The Service balances connections rather than individual requests.

## 14. AWS Deployment

[TO BE COMPLETED BY PERSON B after the deployment]

Planned setup, chosen to stay within the free tier:

- Amazon ECR: private repository for the API image, pushed by GitHub Actions after all checks pass, with a lifecycle rule keeping only the latest few images
- Amazon EC2: one t3.micro instance running the container, with a security group that only opens the API port
- Amazon S3: private bucket with versioning and encryption for model and data artifacts
- CloudWatch: container logs with 7-day retention
- IAM: GitHub Actions assumes a role through OIDC, so no long-lived access keys are stored, and the role can only push to our repository and deploy to our instance
- Cost control: a $5 budget alert set up before anything else; every resource is tagged and deleted after the demo

[ADD SCREENSHOT (Person B): AWS budget alert]

[ADD SCREENSHOT (Person B): image in ECR, running EC2 instance, a /predict call to the public endpoint, CloudWatch logs]

## 15. Monitoring, Drift Detection and Retraining

Operational monitoring: the API exposes Prometheus metrics at /metrics: request count by endpoint and status, latency histogram, predictions per model version, rejected inputs and the predicted sales distribution. Prometheus scrapes them every 5 seconds, and a Grafana dashboard with 12 panels shows them. Four alert rules are defined: API down, error rate above 20%, p95 latency above 0.5 seconds, and model not loaded. During testing we sent a burst of bad requests and the high error rate alert changed from pending to firing.

[ADD SCREENSHOT (Person B): Grafana dashboard with traffic]

[ADD SCREENSHOT (Person B): RetailApiHighErrorRate alert firing]

Data drift and model performance: `src/monitoring/monitor.py` checks a new batch of sales data in three ways. It validates the batch with the same Pandera schema. It compares the distribution of sales and the three history features with Evidently. And it measures the production model's SMAPE on the batch, since the true sales are known.

We had no real data after 2017, so we simulated the next quarter in two ways: a normal batch (same weeks last year plus 5% growth) and a drift batch where half of the items get a 60% demand surge. The spec allows a simulated drift event.

Our first version compared the new quarter with the most recent test period (October to December). Even the normal batch was flagged, because January to March is simply a quieter season. We changed the reference to the same weeks one year earlier (364 days back, so weekdays also line up). We use the Wasserstein distance with a limit of 0.2 per column, and retraining starts when at least half of the columns drift or the SMAPE goes above 20%.

| Scenario | Drift scores | Columns drifted | Production SMAPE on batch | Retrain |
|---|---|---|---|---|
| Normal | 0.10 to 0.13 | 0 of 4 | 13.6% | No |
| Drift | 0.70 to 1.00 | 4 of 4 | 15.5% | Yes |

![Drift report](docs/report_images/drift_report.png)

Figure 32. Evidently report for the drift scenario.

![Drift summary](docs/report_images/drift_summary.png)

Figure 33. The decision written by the monitor.

Retraining is handled by a second Airflow DAG, retail_sales_retraining, which runs weekly:

get_new_batch → check_drift_and_performance → decide → append_new_batch → retrain_pipeline → compare_and_promote (or no_retraining_needed)

When retraining is needed, the batch is added to the raw data and recorded with `dvc add`, which creates a new data version. The full DVC pipeline then runs again, including validation and the quality gate. Finally, `src/models/promote.py` evaluates the new candidate and the current production model on the same latest test data, and only promotes the candidate if its SMAPE is lower.

![Retraining with drift](docs/report_images/retrain_dag_drift.png)

Figure 34. Drift detected: the batch is appended, the model retrained and compared.

![Retraining without drift](docs/report_images/retrain_dag_no_drift.png)

Figure 35. No drift: the retraining branch is skipped.

In our run, version 7 was promoted first. A second batch then also triggered retraining, because the demand surge had ended and the 28-day features changed again. The new version 8 reached 12.28% SMAPE against 12.93% for version 7 and was promoted, with version 7 moving to previous.

![Promotion log](docs/report_images/promote_log.png)

Figure 36. Candidate version 8 compared with production version 7 and promoted.

![Aliases after promotion](docs/report_images/aliases_promoted.png)

Figure 37. Registry aliases after the promotion.

Rollback only moves the production alias. `python -m src.models.promote --rollback` moves production back to the previous version. `--rollback --to-version N` selects a specific approved version. Since versions 7 and 8 were trained on simulated data, we used this to set production back to version 6, which was trained on the real data.

![Rollback](docs/report_images/rollback.png)

Figure 38. After a rollback, version 7 is production again.

![Rollback to version 6](docs/report_images/rollback_v6.png)

Figure 39. Production set back to version 6, the model trained on real data.

How an alert is investigated: first check on the Grafana dashboard whether the problem is errors, latency or health. Rising 400 errors mean clients send unexpected data, so we look at the input validation and the drift report. 500 errors mean a bug, so we read the container logs. High latency points to resources, so we scale out. If drift or a drop in performance is confirmed, the retraining DAG is triggered. Its candidate still has to pass the quality gate and beat production before it is served.

## 16. Security, Privacy and Ethics

- Secrets are never in the code or the repository. Locally they are in git-ignored .env files and DVC's config.local. In CI they are GitHub secrets. In Kubernetes they are a Secret. For AWS we use an OIDC role instead of access keys.
- GitHub secret scanning, push protection and Dependabot are enabled on the public repository.
- Containers run as non-root users, and the API binds only the ports it needs. Airflow and Postgres are only reachable from localhost.
- All API input is validated, the request size is limited, and errors never expose stack traces.
- The dataset contains only aggregated sales numbers and numeric ids, with no customer or personal data. Feast usage telemetry is turned off.
- Every model can be traced to its code, data and feature definitions, and old versions can be restored.

![Security settings](docs/report_images/security_settings.png)

Figure 40. Dependency graph and Dependabot alerts enabled.

![Push protection](docs/report_images/push_protection.png)

Figure 41. Push protection blocks commits that contain known secret formats.

Limitations and possible harm: the model only knows past sales and the calendar. It cannot react to promotions, price changes, holidays or local events, and the forecasts get less reliable further ahead because the history features are frozen at the last known day (we limit forecasts to 28 days for that reason). The data is also much more regular than real retail data. If a store followed the recommendations blindly during an unusual event, it could run out of stock or overstock, so the output should support a human decision rather than replace it. Since all stores are treated the same way, a store with unusual demand patterns could get systematically worse forecasts. The per-store error should be checked before relying on the model.

### Risk assessment

| Risk | Impact | Mitigation |
|---|---|---|
| Bad or corrupted input data reaches training | A wrong model gets trained and served | Pandera validation in every pipeline and in the monitor; the pipeline stops on failure; data tests in CI |
| A weaker model replaces the production model | Worse forecasts and wrong order quantities | Quality gate (SMAPE ≤ 20% and beats baseline), candidate compared with production on the same data, rollback with one command |
| Demand changes over time (data or concept drift) | Forecast quality slowly gets worse | Weekly Evidently drift check and SMAPE check on new labelled data; retraining DAG |
| Leaked credentials (DagsHub token, cloud keys) | Someone could change our data, models or cloud resources | .env and config.local git-ignored, GitHub secrets, push protection, OIDC instead of keys, token rotation if leaked |
| Vulnerable dependencies | The service could be attacked | pip-audit and Trivy in CI, Dependabot, slim image with only serving libraries, documented exceptions |
| Unexpected AWS costs | Charges on a personal account | Budget alert, smallest free-tier resources, tagging, cleanup after the demo |
| Training/serving skew | The API computes features differently from training | One shared feature function, Feast verification at materialise time, tests comparing both paths |

## 17. Problems We Ran Into

A few problems taught us more than the parts that worked first time:

- The newest SQLAlchemy and pathspec releases broke MLflow and DVC. Pinning exact versions fixed it, which showed us why reproducible environments need pinned dependencies.
- On Windows, Git converted line endings to CRLF when switching branches. DVC hashes files byte by byte, so it reported unchanged code as modified. A .gitattributes file forcing LF fixed it for both of us.
- A .gitignore rule ignored the whole data/raw folder, so DVC never saw train.csv.dvc and the dataset was never uploaded to DagsHub. Narrowing the rule to `/data/raw/*.csv` fixed it.
- An experiment branch was merged into main by mistake. We undid it with `git revert`, which keeps the history.
- Docker Desktop stores its disk on C: by default. The Airflow image filled the drive to zero bytes and corrupted Docker's data. We moved Docker's storage to another drive and rebuilt the images.

## 18. Individual Contributions

Ammar Hassan (Person A): dataset selection, data ingestion and Pandera validation, feature engineering, training, tuning and evaluation with the quality gate, inventory optimizer, DVC pipeline and DagsHub setup, MLflow tracking and registry, the reproducibility demo, the Feast feature store and its connection to the API, the Airflow DAG and Docker setup, the Kubeflow pipeline on minikube and its trigger from Airflow, Evidently drift monitoring, the retraining DAG, model promotion and rollback, and the related tests and documentation.

Zohaib Shahid (Person B): Flask REST API with validation and error handling, Docker image and Docker Compose, GitHub Actions CI with security scanning and the required checks, Kubernetes deployment on minikube, Prometheus metrics, Grafana dashboard and alert rules, the BentoML serving path, the AWS deployment, the .gitignore fix for DVC and the idea for the .dvcignore fix, and the related tests and documentation.

Both of us reviewed each other's pull requests, resolved the merge conflicts together and can explain every part of the system.

## 19. How to Reproduce

The README describes every step. In short:

1. Create a Python 3.12 virtual environment and run `pip install -r requirements-dev.txt`.
2. Add the DagsHub token to .dvc/config.local and .env, then run `dvc pull`.
3. Run `dvc repro` to execute the pipeline, and `python -m pytest` to run the tests.
4. Start the API with `python -m src.api.app`, or the full stack with `docker compose up`.
5. Start Airflow with `docker compose up -d` in pipelines/airflow, and Kubeflow on minikube as described in pipelines/kubeflow/README.md.
6. When finished, stop the local services and delete all AWS resources as described in the README.
