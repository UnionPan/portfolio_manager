"""Names shared by the jobs, the tests and the Terraform (pipeline/gcp/ml.tf)."""

from __future__ import annotations

import os

import pyarrow as pa

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "portfolio-manager-lake")
LAKE_DATASET = "pm_lake"
ML_BUCKET = f"{PROJECT}-ml"
FORECASTS_URI = f"gs://{ML_BUCKET}/forecasts"

LOCAL_TRACKING_URI = "http://127.0.0.1:5055"  # `gcloud run services proxy mlflow --port=5055`
TRAIN_EXPERIMENT = "vol-forecast"
FORECAST_EXPERIMENT = "vol-forecast-daily"
MODEL_NAME = "vol-har"
CHAMPION = "champion"

HORIZON = 3                   # trading days: the book rebalances every 2-3 days
EVAL_START = "2020-01-02"     # walk-forward test period starts here
FORECAST_LOOKBACK_DAYS = 60   # calendar days of bars the forecast reads (>= 22 sessions)

# One file per session under forecasts/dt=YYYY-MM-DD/ (`dt` comes from the folder).
FORECASTS_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("as_of", pa.date32()),               # last session used; the forecast covers the next HORIZON
    ("horizon", pa.int64()),
    ("forecast_var", pa.float64()),       # total variance over the horizon
    ("forecast_vol", pa.float64()),       # annualized
    ("var_d", pa.float64()),
    ("var_w", pa.float64()),
    ("var_m", pa.float64()),
    ("model_name", pa.string()),
    ("model_version", pa.string()),
    ("run_id", pa.string()),              # the MLflow run of the forecast job
    ("created_at", pa.timestamp("us", tz="UTC")),
])
