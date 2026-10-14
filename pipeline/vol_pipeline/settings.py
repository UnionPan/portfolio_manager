"""Names shared by the training job, the tests and the Terraform (pipeline/gcp/ml.tf)."""

from __future__ import annotations

import os

import pyarrow as pa

from core import conventions

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "portfolio-manager-lake")
LAKE_DATASET = "pm_lake"

LOCAL_TRACKING_URI = "http://127.0.0.1:5055"  # `gcloud run services proxy mlflow --port=5055`
TRAIN_EXPERIMENT = "vol-forecast"
CHAMPION = "champion"

# docs/portfolio-engine.md: decide with data through session t, trade at the close
# of t+1, hold H sessions. Vol targets therefore cover sessions t+2 .. t+1+H.
HORIZONS, DEFAULT_HORIZON, LAG = conventions.HORIZONS, conventions.DEFAULT_HORIZON, conventions.LAG


def model_name(horizon: int) -> str:
    """One registered model per horizon, each with its own @champion."""
    return f"vol-har-h{horizon}"


EVAL_START = "2020-01-02"     # walk-forward test period starts here

# Every candidate's walk-forward forecasts: each training run's artifact backtest/predictions.parquet.
BACKTEST_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("date", pa.date32()),                # forecast made at this session's close
    ("model", pa.string()),               # candidate: ewma, har_stock, har_shrunk, har_sector
    ("horizon", pa.int64()),
    ("lag", pa.int64()),
    ("forecast_var", pa.float64()),       # total variance over sessions t+1+lag .. t+lag+horizon
    ("target_var", pa.float64()),         # what was realized over those sessions
    ("run_id", pa.string()),              # the MLflow training run
])
