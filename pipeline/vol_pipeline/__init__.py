"""Volatility-forecast pipeline on GCP: train weekly, forecast daily, track in MLflow.

    BigQuery pm_lake.bars_1d (mirror of the AWS lake)
        |
        |-- python -m vol_pipeline.train      Cloud Run job "vol-train", Sat 10:00 ET
        |     purged walk-forward of EWMA and three HAR poolings (experiment
        |     "vol-forecast"), refit the best on all data, register it as a new
        |     version of model "vol-har"; alias "champion" moves only if it beats EWMA
        |
        |-- python -m vol_pipeline.forecast   Cloud Run job "vol-forecast", Tue-Sat 09:00 ET
              load models:/vol-har@champion, forecast the next 3 sessions for every
              symbol, write gs://<project>-ml/forecasts/dt=<session>/forecasts.parquet
              (BigQuery pm_ml.forecasts), log a run in "vol-forecast-daily"

The model math lives in core/volmodels.py; this package only moves data and
records what happened. Both jobs also run from a laptop against the same
MLflow server through `gcloud run services proxy` (see docs/ml-pipeline.md).
"""
