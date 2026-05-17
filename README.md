# Automated Cloud Data Pipeline & Sales Forecasting Service

An end-to-end, production-grade data engineering and machine learning pipeline built to automate the ingestion, processing, and serving of transactional data. The system utilizes a decoupled architecture to separate storage, orchestration, and compute layers, simulating enterprise cloud infrastructure completely offline.

## System Architecture

The architecture consists of three core layers:
1. **Data & Storage Layer (LocalStack S3):** Hosts the raw compressed transaction archives (`.zip`), mimicking an enterprise AWS data lake without cloud overhead.
2. **Orchestration Layer (Apache Airflow):** Schedules and automates data pipeline tasks, handles data extraction, in-memory unzipping, cleaning, and table joining.
3. **Compute & Serving Layer (FastAPI + Docker):** Serves real-time model predictions via a containerized high-performance microservice, isolating dependencies.

---

## Project Structure

```text
walmart-cloud-pipeline/
├── dags/
│   └── walmart_dag.py          # Airflow DAG definition & task scheduling
├── src/
│   ├── build_pipeline.py       # S3 ingestion, stream unzipping, & ETL logic
│   └── main.py                 # FastAPI application & model-inference serving
├── data/                       # Local directory for pipeline validation output (git ignored)
├── Dockerfile                  # Container instructions for the FastAPI microservice
├── requirements.txt            # Project python dependencies
├── .env.example                # Template for environment configuration
└── README.md                   # System documentation
```

> Note: In this repo, Airflow DAGs are not included; the implemented ETL and serving logic lives in `build_pipeline.py` and `main.py`.

---

## Tech Stack & Tools

- **Language:** Python 3.x
- **Storage Simulation:** LocalStack (AWS S3)
- **Orchestration:** Apache Airflow (conceptual layer; ETL logic implemented via script)
- **API Framework:** FastAPI & Uvicorn
- **Containerization:** Docker
- **Data Processing:** Pandas & NumPy
- **Machine Learning:** Scikit-Learn (plus gradient-boosting libs) & Joblib model artifacts

---

## Setup & Installation

### 1) Environment Configuration

Create a `.env` file in the project root directory (copy from `.env.example` if present):

```bash
AWS_ACCESS_KEY_ID=test
AWS_SECRET_ACCESS_KEY=test
AWS_DEFAULT_REGION=us-east-1
AWS_BUCKET_NAME=walmart-model-bucket
AWS_ENDPOINT_URL=http://localhost:4566
```

### 2) Run LocalStack (Local S3)

Ensure Docker is running, then start LocalStack and create the bucket.

```bash
# Start LocalStack in the background
localstack start -d

# Create the S3 bucket
aws --endpoint-url=http://localhost:4566 s3 mb s3://walmart-model-bucket
```

Upload raw inputs (the pipeline expects these keys):

```bash
aws --endpoint-url=http://localhost:4566 s3 cp train.csv.zip s3://walmart-model-bucket/
aws --endpoint-url=http://localhost:4566 s3 cp features.csv.zip s3://walmart-model-bucket/
aws --endpoint-url=http://localhost:4566 s3 cp stores.csv s3://walmart-model-bucket/
```

### 3) Generate the Unified Dataset (ETL)

The ETL merges the required datasets and writes the validation output to `data/unified_walmart_data.csv`.

```bash
python build_pipeline.py
```

### 4) Containerize & Run the Inference API

Build and start the FastAPI microservice:

```bash
# Build the Docker image
docker build -t walmart-api .

# Run the container
docker run -p 8000:8000 --env-file .env walmart-api
```

After startup, open the interactive documentation:

- `http://localhost:8000/docs`

API endpoints:

- `GET /health` — service + model readiness
- `POST /predict` — single prediction
- `POST /predict-batch` — batch predictions

---

## Data Pipeline Flow (ETL)

1. **Health Validation (S3 connectivity):** verify LocalStack/S3 credentials and object retrieval.
2. **In-memory streaming:** downloads `train.csv.zip`, `features.csv.zip`, and `stores.csv` directly into memory.
3. **Extraction:** decompresses CSV content from `.zip` without writing intermediate artifacts to disk.
4. **Deterministic joins:**
   - left-join `train` with `stores` on `Store`
   - left-join with `features` on `Store`, `Date`, and (if available) `IsHoliday`
5. **Output for validation:** writes merged results to `data/unified_walmart_data.csv`.

---

## Model Serving & Prediction

- The API loads pre-trained ensemble artifacts on startup from `model/`:
  - `walmart_ensemble_models.pkl`
  - `walmart_feature_artifacts.pkl`
- `/predict` and `/predict-batch` run a vectorized feature transformation and return:
  - `predicted_weekly_sales`
  - a conservative interval estimate
  - model metadata

---

## Runbook (Production-style)

### Operational checklist

- LocalStack running (`http://localhost:4566`)
- S3 bucket created and expected keys uploaded
- Model artifacts present under `model/`
- Container started with correct `.env`

### Suggested smoke tests

1) Confirm API is up:

- `GET http://localhost:8000/`
- `GET http://localhost:8000/health`

2) Validate a single prediction (example):

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "Store": 1,
    "Dept": 1,
    "Date": "2012-10-26",
    "IsHoliday": false,
    "Temperature": 69.16,
    "Fuel_Price": 3.506,
    "CPI": 223.4442,
    "Unemployment": 6.573,
    "MarkDown1": 4018.91,
    "MarkDown2": 5.80,
    "MarkDown3": 16.85,
    "MarkDown4": 320.19,
    "MarkDown5": 8483.13
  }'
```

---

## Notes for Employers

This project demonstrates:
- Clear separation of concerns (storage → ETL → serving)
- Offline cloud simulation (LocalStack + Docker)
- Production API patterns (health checks, structured schemas, startup artifact loading)
- Vectorized, efficient data transformations suitable for scaling

