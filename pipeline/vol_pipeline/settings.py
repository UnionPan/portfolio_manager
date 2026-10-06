"""Names shared by the jobs, the tests and the Terraform (pipeline/gcp/ml.tf)."""

from __future__ import annotations

import os

import pyarrow as pa

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "portfolio-manager-lake")
LAKE_DATASET = "pm_lake"
ML_BUCKET = f"{PROJECT}-ml"
FORECASTS_URI = f"gs://{ML_BUCKET}/forecasts"
BACKTEST_URI = f"gs://{ML_BUCKET}/backtest/predictions.parquet"  # latest training run, overwritten
SCORES_URI = f"gs://{ML_BUCKET}/scores"                           # dt=<forecast session>/scores.parquet

LOCAL_TRACKING_URI = "http://127.0.0.1:5055"  # `gcloud run services proxy mlflow --port=5055`
TRAIN_EXPERIMENT = "vol-forecast"
FORECAST_EXPERIMENT = "vol-forecast-daily"
LIVE_EXPERIMENT = "vol-forecast-live"
MODEL_NAME = "vol-har"
CHAMPION = "champion"

HORIZON = 3                   # trading days: the book rebalances every 2-3 days
EVAL_START = "2020-01-02"     # walk-forward test period starts here
FORECAST_LOOKBACK_DAYS = 400  # calendar days of bars the forecast reads: HAR needs 22 sessions,
                              # the EWMA baseline ~a year to forget its starting value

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
    ("model_name", pa.string()),          # registered model, or "ewma" for the baseline
    ("model_version", pa.string()),       # registry version ("" for the baseline)
    ("variant", pa.string()),             # candidate name as in the backtest: har_shrunk, ewma, ...
    ("run_id", pa.string()),              # the MLflow run of the forecast job
    ("created_at", pa.timestamp("us", tz="UTC")),
])

# Every candidate's walk-forward forecasts from the latest training run (one file).
BACKTEST_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("date", pa.date32()),                # forecast made at this session's close
    ("model", pa.string()),               # candidate: ewma, har_stock, har_shrunk, har_sector
    ("forecast_var", pa.float64()),       # total variance over the next HORIZON sessions
    ("target_var", pa.float64()),         # what was realized over those sessions
    ("run_id", pa.string()),              # the MLflow training run
])

# Live scores of published forecasts (vol_pipeline.evaluate), one file per forecast session.
SCORES_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("as_of", pa.date32()),               # session the forecast was made
    ("variant", pa.string()),             # har_shrunk, ewma, ...
    ("model_name", pa.string()),
    ("model_version", pa.string()),
    ("forecast_var", pa.float64()),
    ("target_var", pa.float64()),         # realized over the next HORIZON sessions
    ("qlike", pa.float64()),
    ("earnings_window", pa.bool_()),      # an earnings reaction fell in the window
    ("scored_at", pa.timestamp("us", tz="UTC")),
])
