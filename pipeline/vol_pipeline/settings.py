"""Names shared by the jobs, the tests and the Terraform (pipeline/gcp/ml.tf)."""

from __future__ import annotations

import os

import pyarrow as pa

from core import conventions

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "portfolio-manager-lake")
LAKE_DATASET = "pm_lake"
ML_BUCKET = f"{PROJECT}-ml"
FORECASTS_URI = f"gs://{ML_BUCKET}/forecasts"
BACKTEST_DIR = f"gs://{ML_BUCKET}/backtest"                       # h<H>.parquet: latest training run per horizon
SCORES_URI = f"gs://{ML_BUCKET}/scores"                           # dt=<forecast session>/scores.parquet
RISK_SCORES_URI = f"gs://{ML_BUCKET}/risk_scores"                 # dt=<decision session>/h<H>.parquet

LOCAL_TRACKING_URI = "http://127.0.0.1:5055"  # `gcloud run services proxy mlflow --port=5055`
TRAIN_EXPERIMENT = "vol-forecast"
FORECAST_EXPERIMENT = "vol-forecast-daily"
LIVE_EXPERIMENT = "vol-forecast-live"
RISK_EXPERIMENT = "risk-model"                # weekly walk-forward comparison of risk models
RISK_LIVE_EXPERIMENT = "risk-model-live"      # daily scoring of the engine's reported risk
DECISION_EXPERIMENT = "decision-backtest"     # weekly: what each return model earns net of costs
CHAMPION = "champion"

# docs/portfolio-engine.md: decide with data through session t, trade at the close
# of t+1, hold H sessions. Vol targets therefore cover sessions t+2 .. t+1+H.
HORIZONS, DEFAULT_HORIZON, LAG = conventions.HORIZONS, conventions.DEFAULT_HORIZON, conventions.LAG
LEGACY_MODEL = "vol-har"      # before 2026-10-07: H = 3, lag 0 (sessions t+1 .. t+3)


def model_name(horizon: int) -> str:
    """One registered model per horizon, each with its own @champion."""
    return f"vol-har-h{horizon}"


def backtest_uri(horizon: int, directory: str = BACKTEST_DIR) -> str:
    return f"{directory.rstrip('/')}/h{horizon}.parquet"

EVAL_START = "2020-01-02"     # walk-forward test period starts here
FORECAST_LOOKBACK_DAYS = 400  # calendar days of bars the forecast reads: HAR needs 22 sessions,
                              # the EWMA baseline ~a year to forget its starting value

# One file per session under forecasts/dt=YYYY-MM-DD/ (`dt` comes from the folder).
FORECASTS_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("as_of", pa.date32()),               # last session used (t)
    ("horizon", pa.int64()),              # H: the forecast covers sessions t+1+lag .. t+lag+H
    ("lag", pa.int64()),                  # 1 since 2026-10-07; null in older files (meaning 0)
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
    ("horizon", pa.int64()),
    ("lag", pa.int64()),
    ("forecast_var", pa.float64()),       # total variance over sessions t+1+lag .. t+lag+horizon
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
    ("horizon", pa.int64()),
    ("lag", pa.int64()),
    ("forecast_var", pa.float64()),
    ("target_var", pa.float64()),         # realized over sessions t+1+lag .. t+lag+horizon
    ("qlike", pa.float64()),
    ("earnings_window", pa.bool_()),      # an earnings reaction fell in the window
    ("scored_at", pa.timestamp("us", tz="UTC")),
])

# Live scores of the engine's reported risk (vol_pipeline.risk), one file per decision session and horizon.
RISK_SCORES_SCHEMA = pa.schema([
    ("as_of", pa.date32()),               # decision session t (data through its close)
    ("horizon", pa.int64()),              # held over sessions t+1+lag .. t+lag+horizon
    ("lag", pa.int64()),
    ("candidate", pa.string()),           # risk model, as in core.engine.backtest.CANDIDATES
    ("vol_model", pa.string()),
    ("corr_model", pa.string()),
    ("portfolio", pa.string()),           # gmv_long_only, gmv_long_short, equal_weight, book, random
    ("k", pa.int64()),                    # which book of its type
    ("names", pa.int64()),                # names in the universe that day
    ("predicted", pa.float64()),          # the model's variance over the window
    ("flat", pa.float64()),               # the flat-correlation check
    ("reported", pa.float64()),           # what the engine quotes: the larger of the two
    ("realized", pa.float64()),           # simple total return over the window
    ("scored_at", pa.timestamp("us", tz="UTC")),
])
