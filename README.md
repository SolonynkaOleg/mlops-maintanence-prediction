# Intelligent Maintenance Prediction

This repository is the foundation for an MLOps system that predicts equipment maintenance needs from NASA C-MAPSS telemetry. It provides reproducible FD001 preparation, Airflow ingestion, baseline training and MLflow tracking, plus stateless FastAPI inference.

## Setup and usage

Install [uv](https://docs.astral.sh/uv/), then create the environment and prepare the data:

```shell
uv sync
uv run maintenance-prediction prepare-data
```

On the first run, the command downloads the official NASA archive when any required raw FD001 file is absent. Later runs reuse a complete raw dataset. Paths, prediction horizon, asset split ratios, and random seed can be changed explicitly:

```shell
uv run maintenance-prediction prepare-data --raw-dir data/raw --processed-dir data/processed --horizon 30 --train-ratio 0.60 --validation-ratio 0.15 --test-ratio 0.15 --simulation-ratio 0.10 --seed 42
```

Assets are deterministically assigned to exactly one split, and their records remain chronological. The resulting structure is:

```text
data/processed/
  train.parquet
  validation.parquet
  test.parquet
  simulation.parquet
  manifest.json
```

Each Parquet file contains unit and cycle, three operational settings, 21 sensor readings, source split, globally unique asset ID, remaining useful life (`rul`), and `failure_within_horizon`. The manifest records configuration, source checksums, schema, assigned asset IDs, row counts, and class distributions. Raw and processed dataset contents are ignored by Git.

Run the offline test suite with:

```shell
uv run pytest
```

## Explore the dataset

After preparing the Parquet files, launch the compact exploration notebook:

```shell
uv sync --group eda
uv run --group eda jupyter lab notebooks/cmapss_fd001_eda.ipynb
```

The notebook summarizes the manifest and schema, split sizes, label balance, asset lifetimes, representative sensor trajectories, and sensor correlations.

## Train and evaluate the baseline

Prepare the dataset first, then train the reproducible baseline:

```shell
uv run maintenance-prediction prepare-data
uv run maintenance-prediction train-baseline
```

Training reads only `train.parquet`, `validation.parquet`, and `test.parquet`; `simulation.parquet` remains unused. A dummy benchmark and class-balanced logistic regression share median imputation, constant-feature removal, and standard scaling. The classification threshold is selected on validation data only, after which the untouched test split is evaluated once.

Outputs:

```text
artifacts/models/
  baseline-v1.joblib
  baseline-v1.metadata.json
```

The Joblib file contains the complete fitted preprocessing-and-model pipeline. Metadata records the dataset checksum, features, parameters, selected threshold, and row-level plus asset-macro metrics for PR-AUC, ROC-AUC, precision, recall, F1, confusion matrix, and class distribution.

Optional paths, seed, and artifact version can be supplied explicitly:

```shell
uv run maintenance-prediction train-baseline --processed-dir data/processed --artifacts-dir artifacts/models --seed 42 --model-version baseline-v1
```

## Serve predictions locally

The API resolves the MLflow `champion` alias at startup and periodically performs
a safe refresh; it never retrains. Start the local stack, establish a champion,
then run Uvicorn:

```shell
docker compose up -d
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
uv run --group tracking uvicorn maintenance_prediction.api.app:app --host 0.0.0.0 --port 8000
```

Useful endpoints:

- `POST /predict` — one telemetry object or an array of objects;
- `GET /health/live` — process liveness;
- `GET /health/ready` — model readiness;
- `GET /model-info` — model label, MLflow version/run ID, dataset, threshold, horizon, and expected features;
- `GET /docs` and `GET /openapi.json` — generated Swagger UI and OpenAPI contract.

Example prediction request:

```shell
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"cycle":120,"operational_setting_1":0.0,"operational_setting_2":0.0,"operational_setting_3":100.0,"sensor_01":518.67,"sensor_02":642.0,"sensor_03":1580.0,"sensor_04":1400.0,"sensor_05":14.62,"sensor_06":21.61,"sensor_07":554.0,"sensor_08":2388.0,"sensor_09":9050.0,"sensor_10":1.3,"sensor_11":47.5,"sensor_12":521.0,"sensor_13":2388.0,"sensor_14":8140.0,"sensor_15":8.4,"sensor_16":0.03,"sensor_17":392,"sensor_18":2388,"sensor_19":100.0,"sensor_20":39.0,"sensor_21":23.4}'
```

For a batch, send an array containing multiple objects with the same feature contract. `null` values are accepted and handled by the fitted imputer. Identifiers and target-, RUL-, failure-label-, split-related, or unknown fields are rejected.

For standalone compatibility, local Joblib artifacts remain supported explicitly:

```shell
$env:MODEL_SOURCE="local"
$env:MODEL_ARTIFACT_PATH="/path/to/model.joblib"
$env:MODEL_METADATA_PATH="/path/to/model.metadata.json"
uv run uvicorn maintenance_prediction.api.app:app --host 0.0.0.0 --port 8000
```

## Scaled local model serving

The API image does not train during build. Each stateless replica resolves the
MLflow `champion` alias during startup and reports ready only after that model
loads. It then checks the alias periodically, validates a candidate with an
inference smoke test, and atomically swaps bundles. A failed refresh leaves the
previous champion serving. HAProxy is the only publicly exposed serving component, at
`http://localhost:8000`; API replicas remain on the internal Compose network.

Start the stack with three API replicas:

```powershell
docker compose up -d --build --scale api=3
docker compose ps
```

There is intentionally no fixed API container name or host port. HAProxy finds
the scaled `api` service through Docker DNS, distributes requests round-robin,
and removes a replica from routing when its `/health/ready` check fails. Proxy
connect/request/server timeouts are defined in `deploy/haproxy.cfg`; Uvicorn has
a 20-second graceful shutdown window. `MAX_PREDICTION_BATCH_SIZE` in `.env`
defaults to 256 and rejects oversized requests before inference.

Every response contains `X-Instance-ID`, using the replica hostname by default.
In PowerShell, make several fresh requests and inspect the distribution:

```powershell
1..12 | ForEach-Object { (Invoke-WebRequest http://localhost:8000/health/ready).Headers['X-Instance-ID'] }
```

Run the concurrent load test against a real test-set record:

```powershell
uv run python scripts/load_test.py --url http://localhost:8000 --requests 300 --concurrency 30
```

It prints total requests, successes/errors, throughput, average latency, p95,
p99, and successful requests per instance. The opt-in integration test exercises
the same public route:

```powershell
$env:RUN_LOAD_BALANCER_INTEGRATION="1"
uv run pytest tests/integration/test_load_balancer.py -v
```

After changing the `champion` alias, replicas refresh within
`CHAMPION_REFRESH_INTERVAL_SECONDS` (10 seconds by default):

```powershell
1..12 | ForEach-Object {
  (Invoke-RestMethod http://localhost:8000/model-info).mlflow_model_version
  Start-Sleep -Seconds 2
}
```

A manual `docker compose restart api` remains available when an immediate full
replica restart is intentionally desired.

Compose scaling is deliberately local and manual: it provides no autoscaling,
rolling deployment, cross-host scheduling, or highly available proxy. Restarting
all replicas together may briefly interrupt traffic. Those concerns belong to a
later orchestrated deployment increment.

## Replay production telemetry with delayed labels

The replay service reads the champion dataset's immutable
`processed/<dataset-version>/simulation.parquet` object from MinIO and persists
its cursor and predictions in the dedicated `replay` PostgreSQL database. It is
available at `http://localhost:8001` when the normal Compose stack is running.

Replay order is `(cycle, asset_id)`. A batch never crosses a cycle boundary, so
no future cycle is sent while records for the current cycle remain. The HTTP
prediction payload is built strictly from `/model-info.expected_features` and
cannot contain `asset_id`, source split, RUL, failure labels, or hidden future
rows. Ground truth is kept in a separate internal ledger and becomes eligible
only after the configured horizon passes or failure becomes observable.

Start three prediction replicas and the replay service:

```powershell
docker compose up -d --build --scale api=3
curl http://localhost:8001/health/ready
```

Reset the persisted coursework demo, start slowly, then pause after initial
predictions to inspect pending labels:

```powershell
Invoke-RestMethod -Method Post http://localhost:8001/replay/reset
Invoke-RestMethod -Method Post -ContentType application/json -Body '{"speed":1,"batch_size":32}' http://localhost:8001/replay/start
Start-Sleep -Milliseconds 500
Invoke-RestMethod -Method Post http://localhost:8001/replay/pause
Invoke-RestMethod http://localhost:8001/replay/status
Invoke-RestMethod http://localhost:8001/replay/labels
Invoke-RestMethod 'http://localhost:8001/replay/predictions?limit=5'
```

Resume, then increase the accelerated rate. `speed` is processed batches per
real second; `batch_size` is capped further at the current logical cycle:

```powershell
Invoke-RestMethod -Method Post http://localhost:8001/replay/resume
Invoke-RestMethod -Method Post -ContentType application/json -Body '{"speed":100,"batch_size":32}' http://localhost:8001/replay/start
Start-Sleep -Seconds 2
Invoke-RestMethod http://localhost:8001/replay/labels
Invoke-RestMethod http://localhost:8001/replay/metrics
```

Control and inspection endpoints:

- `POST /replay/start` — start or idempotently reconfigure speed/batch size;
- `POST /replay/pause`, `POST /replay/resume` — persistent flow control;
- `POST /replay/reset` — clear this dataset's replay predictions and cursor;
- `GET /replay/status` — cursor, progress, logical cycle and configuration;
- `GET /replay/predictions?limit=20` — recent persisted predictions;
- `GET /replay/labels` — pending versus matured counts;
- `GET /replay/metrics` — metrics calculated from matured labels only.

Restarting the replay container resumes from its PostgreSQL cursor without
duplicating `(dataset_version, asset_id, cycle)` predictions. Set
`REPLAY_DATASET_VERSION` only when explicitly pinning a version; by default the
service uses the champion dataset when present in storage, otherwise the sole
stored simulation version. Multiple stored versions require an explicit pin.
`REPLAY_SPEED`,
`REPLAY_BATCH_SIZE`, and `REPLAY_REQUEST_TIMEOUT_SECONDS` are documented in
`.env.example`.

## Generate a ranked maintenance plan

Maintenance prioritization is a separate business layer over persisted replay
predictions; changing its weights or thresholds does not retrain or reload the
ML model. For each simulation asset, the first startup creates deterministic
metadata from `PRIORITY_METADATA_SEED`: criticality, estimated downtime cost per
hour, maintenance cost, and production line. Existing rows are preserved.

The default score is:

```text
0.60 × latest failure probability
+ 0.25 × normalized criticality
+ 0.15 × log/min-max normalized downtime cost per hour
```

Weights must sum to one. Default inclusive level thresholds are medium `0.35`,
high `0.60`, and critical `0.80`. Configure them with the `PRIORITY_*` values in
`.env.example`, then restart `replay`. Maintenance cost is reported as context
but is deliberately not included in the current scoring rule.

Generate and persist an audited plan through the endpoint:

```powershell
Invoke-RestMethod -Method Post 'http://localhost:8001/maintenance/plan?limit=10'
```

Or use the CLI command, which calls the same replay endpoint:

```powershell
uv run maintenance-prediction maintenance-plan --limit 10
```

Illustrative response item:

```json
{
  "rank": 1,
  "asset_id": "train:090",
  "latest_cycle": 34,
  "failure_probability": 0.71,
  "priority_score": 0.826,
  "priority_level": "critical",
  "criticality": "critical",
  "downtime_cost_per_hour": 9500.0,
  "maintenance_cost": 2750.0,
  "location": "Line C",
  "recommended_action": "inspect immediately",
  "model_version": "3",
  "model_run_id": "...",
  "explanation": "Score components from model probability and normalized business context; no failure cause or exact cost saving is inferred."
}
```

Only the highest-cycle persisted prediction for each asset is eligible. Assets
without predictions are omitted and counted in `missing_prediction_count`.
Every generated plan receives a unique ID and timestamp and is stored with its
configuration and ranked items. Read the latest audited snapshot with:

```powershell
Invoke-RestMethod http://localhost:8001/maintenance/plans/latest
```

Later, replace generated metadata manually without changing replay or inference:

```powershell
Invoke-RestMethod -Method Put `
  -ContentType application/json `
  -Body '{"criticality":"critical","downtime_cost_per_hour":12000,"maintenance_cost":3500,"location":"Line A"}' `
  'http://localhost:8001/maintenance/assets/train%3A090/metadata'
```

The recommendation is a prioritization aid only. It does not identify failure
causes, estimate exact savings, or create work orders automatically.

## Local Airflow and S3-compatible storage

The local Compose stack contains PostgreSQL 16, MinIO, MLflow, the champion-serving API, automatic bucket initialization, and an Airflow 3.3 LocalExecutor deployment. It uses persistent named volumes and does not require a cloud account. Allocate at least 4 GB of memory to Docker Desktop.

Create a local environment file before the first start. Values in `.env.example` are coursework-only defaults, not production credentials:

```powershell
Copy-Item .env.example .env
```

Change the values in `.env` if desired; `.env` is ignored by Git. Then initialize and start the stack:

```powershell
docker compose up --build airflow-init
docker compose up -d
docker compose ps
```

Local services:

- Airflow UI: `http://localhost:8080`, using `AIRFLOW_USERNAME` and `AIRFLOW_PASSWORD` from `.env`;
- MLflow UI: `http://localhost:5000`;
- prediction API: `http://localhost:8000`;
- MinIO console: `http://localhost:9001`, using `MINIO_ROOT_USER` and `MINIO_ROOT_PASSWORD`;
- MinIO S3 API: `http://localhost:9000`.

The `minio-init` service creates the private `S3_BUCKET` automatically. Trigger the ingestion DAG from the Airflow UI, or use:

```powershell
docker compose exec airflow-scheduler airflow dags trigger cmapss_dataset_ingestion
docker compose exec airflow-scheduler airflow dags list-runs cmapss_dataset_ingestion
```

The DAG downloads or reuses the official C-MAPSS source, uploads immutable raw files, calls the existing preparation pipeline, uploads all prepared artifacts, and reads every object back to verify its SHA-256 checksum. An identical rerun reuses the same objects; different bytes at an existing versioned key fail instead of being overwritten.

Expected bucket structure:

```text
maintenance-data/
  raw/<dataset-version>/
    train_FD001.txt
    test_FD001.txt
    RUL_FD001.txt
  processed/<dataset-version>/
    train.parquet
    validation.parquet
    test.parquet
    simulation.parquet
    manifest.json
  models/<model-version>/
    ...
```

The `models/` prefix is reserved for a later model-publishing workflow; this DAG uploads dataset artifacts only. Each uploaded object stores its SHA-256 in S3 user metadata.

Inspect uploaded objects in the MinIO console, or from the command line:

```powershell
docker compose run --rm --entrypoint /bin/sh minio-init -c 'mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" && mc tree --files "local/$S3_BUCKET"'
```

Run the opt-in MinIO integration test while the stack is running:

```powershell
$env:RUN_MINIO_INTEGRATION="1"
$env:S3_ENDPOINT_URL="http://localhost:9000"
$env:S3_ACCESS_KEY=(Get-Content .env | Select-String '^MINIO_ROOT_USER=').Line.Split('=')[1]
$env:S3_SECRET_KEY=(Get-Content .env | Select-String '^MINIO_ROOT_PASSWORD=').Line.Split('=')[1]
$env:S3_BUCKET=(Get-Content .env | Select-String '^S3_BUCKET=').Line.Split('=')[1]
uv run pytest tests/integration/test_minio.py -v
```

Stop containers while preserving data:

```powershell
docker compose down
```

To intentionally delete all PostgreSQL, MinIO, Airflow log/config, and pipeline-work volumes, use `docker compose down --volumes`.

## Track training with MLflow

MLflow is part of the same local Compose stack. Its metadata and Model Registry
use the dedicated `MLFLOW_POSTGRES_DB` database in PostgreSQL, while run and
model artifacts are proxied by the MLflow server into the existing MinIO bucket
under `mlflow-artifacts/`. Training clients therefore need only the tracking URL,
not direct object-storage credentials.

Install the optional tracking dependencies and start the stack:

```powershell
uv sync --group dev --group tracking
docker compose up -d --build
docker compose ps
```

Open the MLflow UI at `http://localhost:5000`. Run tracked training against an
already prepared dataset with:

```powershell
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
uv run --group tracking maintenance-prediction train-baseline --track-mlflow --model-version baseline-v1
```

The command preserves the normal local Joblib and metadata outputs. In addition,
it creates or reuses the `failure-prediction` experiment and logs the dataset
version, source manifest, Git commit when available, parameters, feature list,
selected threshold, train/validation/test metrics, confusion matrices,
evaluation report, and fitted sklearn pipeline.

Every successful tracked run is registered under the stable
`maintenance-failure-baseline` model name. When no champion exists, the first
approved Logistic Regression baseline becomes the initial `champion`. Later
baseline runs do not silently replace it. Inspect versions in
**Models → maintenance-failure-baseline** in the MLflow UI, or from Python:

```powershell
uv run --group tracking python -c "from mlflow import MlflowClient; print(MlflowClient('http://localhost:5000').search_model_versions(\"name = 'maintenance-failure-baseline'\"))"
```

In MinIO, MLflow data appears at:

```text
maintenance-data/
  mlflow-artifacts/
    <experiment-id>/
      <run-or-model-artifacts>/
```

Configuration is controlled by `MLFLOW_TRACKING_URI`,
`MLFLOW_EXPERIMENT_NAME`, `MLFLOW_REGISTERED_MODEL_NAME`,
`MLFLOW_POSTGRES_DB`, and `MLFLOW_ARTIFACT_ROOT`; safe local defaults are
documented in `.env.example`.

## Champion/challenger demo

The challenger is a deterministic, class-balanced Random Forest built from the
existing scikit-learn dependency. It fits only on train, selects its threshold
only on validation, and is compared with champion on the same untouched test
split.

Start infrastructure and ensure the prepared dataset exists:

```powershell
uv sync --group tracking
docker compose up -d --build
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
uv run maintenance-prediction prepare-data
```

If the registry is empty, create the approved Logistic Regression baseline. It
becomes champion only because no champion exists:

```powershell
uv run --group tracking maintenance-prediction train-baseline --track-mlflow --model-version baseline-initial
```

Train and register the challenger under the same stable model name:

```powershell
uv run --group tracking maintenance-prediction train-challenger --model-version random-forest-v1
```

Run the auditable comparison. This records the decision but never moves the
champion alias:

```powershell
uv run --group tracking maintenance-prediction compare-models
Get-Content artifacts/evaluations/latest.json
```

Default gates, configurable in `.env`, are:

- test PR-AUC improvement of at least `PROMOTION_MIN_PR_AUC_IMPROVEMENT=0.01`;
- recall drop no greater than `PROMOTION_MAX_RECALL_DROP=0.02`;
- successful MLflow artifact loading;
- a five-record probability inference smoke test.

If every gate passed, explicitly promote; replicas then safely refresh the alias:

```powershell
uv run --group tracking maintenance-prediction promote-challenger
curl http://localhost:8000/model-info
```

If any gate failed, explicitly reject it and record a reason:

```powershell
uv run --group tracking maintenance-prediction reject-challenger --reason "PR-AUC improvement gate failed"
```

Promotion changes `champion` only after the explicit command. The prior version
remains registered. Roll back by exact version:

```powershell
uv run --group tracking maintenance-prediction rollback-champion --version 1
curl http://localhost:8000/model-info
```

Version-specific and latest reports are written under `artifacts/evaluations/`;
the same machine-readable report and comparison metrics are logged to the
`failure-prediction` MLflow experiment.

## Run the automated end-to-end Airflow ML pipeline

The `cmapss_end_to_end_ml_pipeline` DAG connects the existing ingestion,
preparation, training, MLflow registry, promotion, serving refresh, and inference
components. DAG code passes only versions, paths, checksums, and compact metadata
through XCom; datasets remain in MinIO or the shared pipeline work volume.

Start the complete stack with three prediction replicas:

```powershell
docker compose up --build airflow-init
docker compose up -d --build --scale api=3
docker compose ps
```

Trigger one run and monitor every task:

```powershell
docker compose exec airflow-scheduler airflow dags trigger cmapss_end_to_end_ml_pipeline
docker compose exec airflow-scheduler airflow dags list-runs cmapss_end_to_end_ml_pipeline
docker compose exec airflow-scheduler airflow tasks states-for-dag-run `
  cmapss_end_to_end_ml_pipeline '<run-id>'
```

The task sequence is:

```text
ingest_source
→ validate_and_prepare
→ store_processed_artifacts
→ validate_stored_dataset
→ materialize_training_inputs
→ select_challenger_parameters
→ train_and_register_challenger
→ compare_with_champion
→ promote_or_reject
→ verify_serving
→ inference_smoke_test
→ save_summary
```

Set `HYPERPARAM_SEARCH_ENABLED=true` to run the bounded validation-only search.
Candidate lists and `HYPERPARAM_SEARCH_MAX_TRIALS` are configurable in `.env`.
The default is disabled, so the established Random Forest parameters are used.

A challenger that fails a promotion gate is explicitly rejected and the DAG
continues successfully with the unchanged champion. Validation, training,
artifact compatibility, serving refresh, or inference failures stop downstream
checks. The final immutable summary is stored at:

```text
pipeline-runs/<dataset-version>/<airflow-run-version>/summary.json
```

It records dataset version, Airflow run ID, MLflow training/evaluation run IDs,
registered challenger version, gate results, promotion decision, final champion,
serving version, smoke result, and per-stage status. Inspect it in MinIO or run:

```powershell
docker compose run --rm --entrypoint /bin/sh minio-init -c `
  'mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" && mc find "local/$S3_BUCKET/pipeline-runs" --name summary.json'
```

## Local Kubeflow Pipelines coursework demo

Kubeflow is an additional **local** orchestrator. It does not replace Airflow,
MinIO, MLflow, PostgreSQL, or FastAPI. Airflow remains responsible for source
data gathering and immutable ingestion; after validation it submits one KFP v2
run for the dataset/Airflow-run pair.

```text
Airflow ingestion
  -> raw/<dataset-version>/ in MinIO
  -> idempotent KFP submission
       -> resolve and checksum raw data
       -> process/split with the existing preparation module
       -> optional small validation-only parameter search
       -> train and register Random Forest challenger in MLflow
       -> compare champion/challenger on untouched test.parquet
       -> promote or reject using existing gates
       -> verify FastAPI champion and run inference smoke test
       -> pipeline-runs/<dataset-version>/<run>/summary.json in MinIO
```

The `simulation.parquet` split is stored but is never passed to training,
threshold selection, or promotion evaluation. KFP task inputs contain only
dataset versions, object URIs, run IDs, and small JSON parameters.

### Local prerequisites and pinned versions

- Windows PowerShell 5.1 or newer;
- Docker Desktop with Linux containers and at least 10 GB memory recommended;
- `kubectl` (tested with 1.32);
- `uv`;
- `kind v0.31.0` (the setup script installs and checksum-verifies it under
  `.tools/` when missing);
- KFP Standalone development manifests `2.16.0`;
- KFP SDK, Kubernetes plugin, pipeline spec, and server API `2.16.1`;
- component image `maintenance-prediction-kfp:0.1.0`.

The dedicated cluster is always named `mlops-kfp`. Its kubeconfig is stored at
`artifacts/kfp/kubeconfig`; commands never rely on or modify the current global
Kubernetes context.

### Setup and run

Copy `.env.example` to `.env` if custom local credentials are required. Never
commit `.env`. Then run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\kfp_local.ps1 setup
powershell -ExecutionPolicy Bypass -File scripts\kfp_local.ps1 run
```

`setup` builds/starts Compose, creates only `mlops-kfp`, installs KFP
Standalone, creates runtime ConfigMap/Secret, builds the versioned component
image, loads it into kind, and waits for required deployments. `run` triggers
`cmapss_dataset_ingestion`; its final `trigger_kubeflow` task submits KFP.
A valid challenger rejection is a successful KFP run.

Check status without changing resources:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\kfp_local.ps1 status
docker compose exec airflow-scheduler airflow dags list-runs -d cmapss_dataset_ingestion
kubectl --kubeconfig artifacts\kfp\kubeconfig get workflows,pods -n kubeflow
```

The compiled, version-controlled KFP v2 contract is
`deploy/kfp/compiled/maintenance-prediction.yaml`. Recompile it after graph
changes with:

```powershell
uv run --group kfp python scripts/compile_kfp_pipeline.py
```

### Local UIs and networking

- Airflow: `http://localhost:8080`
- Kubeflow Pipelines: `http://localhost:8081`
- KFP API: `http://localhost:8888`
- MLflow: `http://localhost:5000`
- MinIO console: `http://localhost:9001`
- load-balanced FastAPI: `http://localhost:8000/docs`

The kind node maps fixed NodePorts only in `mlops-kfp`. KFP pods reach Compose
through Kubernetes `ExternalName` services resolving `host.docker.internal`:
`minio-local`, `mlflow-local`, and `prediction-api-local`. Credentials are
in the runtime-only `maintenance-runtime-secrets` Secret and are never embedded
in the compiled YAML.

Optional fallback port-forwards (using alternate ports so they do not conflict
with the normal mappings):

```powershell
kubectl --kubeconfig artifacts\kfp\kubeconfig -n kubeflow port-forward svc/ml-pipeline-ui 18081:80
kubectl --kubeconfig artifacts\kfp\kubeconfig -n kubeflow port-forward svc/ml-pipeline 18888:8888
```

### Verify the demonstration

In MinIO, inspect:

```text
raw/<dataset-version>/...
processed/<dataset-version>/train.parquet
processed/<dataset-version>/validation.parquet
processed/<dataset-version>/test.parquet
processed/<dataset-version>/simulation.parquet
processed/<dataset-version>/manifest.json
kfp-triggers/<dataset-version>/<airflow-run>/trigger.json
pipeline-runs/<dataset-version>/<airflow-run>/evaluation.json
pipeline-runs/<dataset-version>/<airflow-run>/summary.json
mlflow-artifacts/...
```

In MLflow, open experiment `failure-prediction`, inspect the challenger run,
evaluation report, model artifact, and registered model
`maintenance-failure-baseline`. Verify the `challenger` and `champion` aliases.
Finally compare `/model-info` with the `champion` alias and call `/predict`.

Coursework presentation checklist:

- Airflow: successful immutable ingestion and `trigger_kubeflow` task;
- Kubeflow: all component tasks and a `Succeeded` run;
- MinIO: raw/processed artifacts, trigger marker, evaluation, final summary;
- MLflow: parameters, row/asset metrics, model artifact, registered candidate,
  gates, and aliases;
- FastAPI: ready state, champion version in `/model-info`, successful `/predict`.

### Troubleshooting and cleanup

- If Docker builds report transient PyPI DNS failures, verify Docker Desktop DNS
  and retry only after connectivity returns.
- The upstream dev `proxy-agent` is GCE-specific and cannot register against
  `metadata.google.internal`; setup intentionally scales it to zero because UI
  and API use local NodePorts.
- If metadata-grpc started before MySQL, rerun `setup`; it waits for MySQL and
  restarts only that deployment.
- If a component shows `ImagePullBackOff`, rebuild/load it with
  `docker build -f Dockerfile.kfp -t maintenance-prediction-kfp:0.1.0 .` and
  `.\.tools\kind.exe load docker-image maintenance-prediction-kfp:0.1.0 --name mlops-kfp`.
- Use `kubectl --kubeconfig artifacts\kfp\kubeconfig logs -n kubeflow <pod> -c main`
  for component errors.

Delete only the dedicated Kubeflow cluster; Compose data is preserved:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\kfp_local.ps1 cleanup
```

Stop Compose without deleting its persistent data:

```powershell
docker compose down
```

Only when intentional, delete project Compose volumes with
`docker compose down --volumes`. Neither cleanup command touches another
Kubernetes cluster.

## Optional AWS SageMaker Pipelines target

AWS is an additional deployment target. The local Airflow, MinIO, MLflow,
PostgreSQL, replay, and load-balanced API stack is unchanged. Nothing in the
commands below creates paid jobs or endpoints until you explicitly run the
CloudFormation deployment or start a managed pipeline execution.

### Prerequisites and authentication

Install AWS CLI v2, Docker Desktop for Local Mode, and the optional Python group:

```powershell
uv sync --group dev --group aws
aws --version
docker version
```

Use short-lived AWS IAM Identity Center credentials instead of access keys:

```powershell
aws configure sso --profile maintenance-dev
aws sso login --profile maintenance-dev
aws sts get-caller-identity --profile maintenance-dev
```

The caller creating the stack/pipeline needs CloudFormation permissions and
`iam:PassRole` for the generated execution role. The execution role itself is
limited to the project S3 bucket, project-prefixed SageMaker jobs, model group,
and endpoint resources.

### Inspect and create infrastructure manually

The template creates one encrypted, versioned, private S3 bucket, one tagged
SageMaker execution role, and one tagged Model Package Group. The bucket has a
`Retain` deletion policy. No custom ECR repository is needed because the
pipeline uses the AWS-managed scikit-learn `1.4-2` script-mode image.

Validate the template without creating resources:

```powershell
$PROFILE = "maintenance-sso"
$REGION = "eu-central-1"
$BUCKET = "replace-with-a-globally-unique-maintenance-bucket"
$STACK = "maintenance-prediction-dev"

aws cloudformation validate-template `
  --profile $PROFILE --region $REGION `
  --template-body file://deploy/sagemaker/infrastructure.yaml
```

Only after reviewing the template, create the three resources:

```powershell
aws cloudformation deploy `
  --profile $PROFILE --region $REGION `
  --stack-name $STACK `
  --template-file deploy/sagemaker/infrastructure.yaml `
  --capabilities CAPABILITY_NAMED_IAM `
  --parameter-overrides `
    ProjectName=maintenance-prediction EnvironmentName=dev BucketName=$BUCKET `
  --tags project=maintenance-prediction environment=dev

$ROLE_ARN = aws cloudformation describe-stacks `
  --profile $PROFILE --region $REGION --stack-name $STACK `
  --query "Stacks[0].Outputs[?OutputKey=='SageMakerExecutionRoleArn'].OutputValue" `
  --output text
```

### Stage immutable inputs and code

Prepare locally first, then use its reproducible dataset version. Upload only
the three source files; prepared outputs are produced by `ValidateAndPrepare`:

```powershell
uv run maintenance-prediction prepare-data
$DATASET_VERSION = (Get-Content data/processed/manifest.json | ConvertFrom-Json).dataset_version

aws s3 cp data/raw/train_FD001.txt "s3://$BUCKET/raw/$DATASET_VERSION/train_FD001.txt" --profile $PROFILE --region $REGION
aws s3 cp data/raw/test_FD001.txt "s3://$BUCKET/raw/$DATASET_VERSION/test_FD001.txt" --profile $PROFILE --region $REGION
aws s3 cp data/raw/RUL_FD001.txt "s3://$BUCKET/raw/$DATASET_VERSION/RUL_FD001.txt" --profile $PROFILE --region $REGION
```

Package only Python sources and runtime requirements. Large data and artifacts
are excluded and `artifacts/sagemaker/` is ignored by Git:

```powershell
uv run --group aws python scripts/sagemaker_pipeline.py package-code
$CODE_SHA = (Get-FileHash artifacts/sagemaker/sourcedir.tar.gz -Algorithm SHA256).Hash.ToLowerInvariant()
$CODE_URI = "s3://$BUCKET/code/$DATASET_VERSION/$CODE_SHA/sourcedir.tar.gz"
aws s3 cp artifacts/sagemaker/sourcedir.tar.gz $CODE_URI --profile $PROFILE --region $REGION
```

The checksum-addressed code prefix is immutable: an identical rerun reuses the
same object, while changed source code receives a new key without overwriting a
previous pipeline bundle.

`FrameworkImageUri` is a pipeline parameter because AWS-managed ECR account IDs
are region-specific. For `eu-central-1`, the current scikit-learn 1.4 example is:

```text
492215442770.dkr.ecr.eu-central-1.amazonaws.com/sagemaker-scikit-learn:1.4-2-cpu-py3
```

Confirm the correct account/URI for another region in the AWS SageMaker
framework-container table before starting a run.

### Offline definition and Local Mode validation

Compile the complete managed definition using fake local SDK credentials. This
does not call AWS, upload anything, create a pipeline, or start a job:

```powershell
uv run --group aws python scripts/sagemaker_pipeline.py definition `
  --role-arn $ROLE_ARN --code-s3-uri $CODE_URI `
  --region $REGION --pipeline-name maintenance-prediction-dev `
  --environment dev --output artifacts/sagemaker/pipeline.json

Get-Content artifacts/sagemaker/pipeline.json | ConvertFrom-Json | Select-Object -ExpandProperty Steps
```

Add `--enable-tuning` to compile the `TuningStep` variant. Add `--local-mode`
to compile the Local Mode subset containing `ValidateAndPrepare` and
`TrainChallenger`. SageMaker Pipeline Local Mode supports processing and
training but not tuning or Model Registry steps; it is experimental on Windows,
requires Docker, and still uses Amazon S3 for inputs/outputs.

### Create and execute the managed pipeline

Copy the example parameters and replace `YOUR_BUCKET`, dataset version, endpoint,
and the region-specific framework image URI. The checked-in demo parameters use
on-demand Serverless Inference with 2048 MB, maximum concurrency 1, and no
provisioned concurrency. Set `UseServerlessInference=false` to use the
`InferenceInstanceType` real-time fallback:

```powershell
Copy-Item deploy/sagemaker/pipeline-parameters.example.json artifacts/sagemaker/parameters.json

uv run --group aws python scripts/sagemaker_pipeline.py upsert `
  --profile $PROFILE --role-arn $ROLE_ARN --code-s3-uri $CODE_URI `
  --region $REGION --pipeline-name maintenance-prediction-dev --environment dev

uv run --group aws python scripts/sagemaker_pipeline.py start `
  --profile $PROFILE --role-arn $ROLE_ARN --code-s3-uri $CODE_URI `
  --region $REGION --pipeline-name maintenance-prediction-dev --environment dev `
  --parameters artifacts/sagemaker/parameters.json
```

Use `--enable-tuning --tuning-max-jobs 4 --tuning-parallel-jobs 2` on both
commands for the bounded tuning definition. Keep `EnableDeployment=false` until
the evaluation, IAM scope, endpoint name, and expected cost have been reviewed.

Monitor without changing the run:

```powershell
aws sagemaker list-pipeline-executions --pipeline-name maintenance-prediction-dev --profile $PROFILE --region $REGION
aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn '<execution-arn>' --profile $PROFILE --region $REGION
aws s3 ls "s3://$BUCKET/pipeline-runs/$DATASET_VERSION/" --recursive --profile $PROFILE --region $REGION
aws sagemaker list-model-packages --model-package-group-name maintenance-prediction-dev --profile $PROFILE --region $REGION
```

Each execution stores `evaluation.json`, `pipeline-summary.json`, and, when
deployment runs, `smoke/smoke-test.json` under
`pipeline-runs/<dataset-version>/<pipeline-execution-id>/`. Passed candidates
are registered `Approved`; failed gates produce a `Rejected` model version and a
successful pipeline outcome. Earlier approved packages are never deleted or
downgraded, so their ARN remains available for rollback.

### Endpoint invocation

Deployment happens only with `EnableDeployment=true`. It remains disabled in
the example parameters. After the pipeline smoke test passes, invoke the
endpoint with the same JSON `instances` contract:

```powershell
aws sagemaker-runtime invoke-endpoint `
  --profile $PROFILE --region $REGION `
  --endpoint-name maintenance-prediction-dev `
  --content-type application/json --accept application/json `
  --body fileb://request.json artifacts/sagemaker/response.json
Get-Content artifacts/sagemaker/response.json
```

### Cost warning and cleanup

The default non-tuning run requests one `ml.m5.large` at a time for preparation,
training, evaluation, and final-summary processing. In `eu-central-1`, the AWS
Price List API returned `$0.138/hour` for `ml.m5.large` processing and training
on 2026-08-22; verify again before execution. Tuning can create up to four
training jobs with two running concurrently. If deployment is enabled, two
additional short processing jobs run. The demo's on-demand serverless endpoint
has usage-based request duration and data-processing charges but no provisioned
concurrency; the real-time fallback remains billable continuously until
deleted. S3 objects, versioned noncurrent objects, CloudWatch logs, and model
artifacts can incur smaller charges. Check current regional AWS pricing and
service quotas before approval.

If a new AWS account fails before creating the first job with an account-level
limit of `0 Instances`, inspect the Frankfurt quotas:

```powershell
aws service-quotas get-service-quota --service-code sagemaker --quota-code L-8541302D --profile $PROFILE --region $REGION
aws service-quotas get-service-quota --service-code sagemaker --quota-code L-611FA074 --profile $PROFILE --region $REGION
```

`L-8541302D` is the `ml.m5.large` processing-job quota and `L-611FA074` is
the corresponding training-job quota. Request a value of `1` for both through
Service Quotas before rerunning the pipeline. A quota request does not launch a
job; wait until both requests show `APPROVED` before starting another paid
execution.

Delete the exact endpoint first. Inspect names before deleting configurations or
models so an older rollback target is not removed accidentally:

```powershell
aws sagemaker delete-endpoint --endpoint-name maintenance-prediction-dev --profile $PROFILE --region $REGION
aws sagemaker list-endpoint-configs --name-contains maintenance-prediction-dev --profile $PROFILE --region $REGION
aws sagemaker delete-endpoint-config --endpoint-config-name '<exact-config-name>' --profile $PROFILE --region $REGION
aws sagemaker list-models --name-contains maintenance-prediction-dev --profile $PROFILE --region $REGION
aws sagemaker delete-model --model-name '<exact-model-name>' --profile $PROFILE --region $REGION
aws sagemaker delete-pipeline --pipeline-name maintenance-prediction-dev --profile $PROFILE --region $REGION
```

Temporary objects expire after seven days. To remove them earlier, preview and
then run the exact-prefix deletion:

```powershell
aws s3 rm "s3://$BUCKET/temporary/" --recursive --dryrun --profile $PROFILE --region $REGION
aws s3 rm "s3://$BUCKET/temporary/" --recursive --profile $PROFILE --region $REGION
```

CloudFormation retains the data bucket. Delete model package versions only when
rollback is no longer needed, empty the bucket manually if desired, and then
delete the stack:

```powershell
aws cloudformation delete-stack --stack-name $STACK --profile $PROFILE --region $REGION
```
