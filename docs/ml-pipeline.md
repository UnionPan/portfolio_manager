# ML pipeline: volatility forecasts and risk checks on GCP

The data stays on AWS (collectors, S3, Athena; see `data-pipeline.md`).
A daily copy lands in GCP, and everything ML happens there.

```
AWS lake (S3) --daily 12:30 UTC--> gs://portfolio-manager-lake-mirror --> BigQuery pm_lake.bars_1d
                                                                              |
  Cloud Scheduler                                                             |
    Sat 10:00 ET  --> Cloud Run job vol-train ----------- reads --------------+
                        per horizon H: walk-forward EWMA vs HAR, log to MLflow,
                        register vol-har-h<H> vN, move its @champion if it beats EWMA
                        --> gs://portfolio-manager-lake-ml/backtest/h<H>.parquet
                        --> BigQuery pm_ml.backtest   (every model's walk-forward forecasts)
    Tue-Sat 09:00 ET --> Cloud Run job vol-forecast ----- reads --------------+
                        each horizon's @champion and the EWMA baseline, every symbol
                        --> gs://portfolio-manager-lake-ml/forecasts/dt=<session>/forecasts.parquet
                        --> BigQuery pm_ml.forecasts  (one row per symbol, session, horizon and variant)
    Tue-Sat 09:30 ET --> Cloud Run job vol-evaluate --- grades forecasts whose window has passed
                        --> gs://portfolio-manager-lake-ml/scores/dt=<session>/scores.parquet
                        --> BigQuery pm_ml.forecast_scores; email if a champion falls behind EWMA
    Tue-Sat 10:00 ET --> Cloud Run job risk-evaluate -- the engine's reported risk vs realized
                        --> gs://portfolio-manager-lake-ml/risk_scores/dt=<session>/h<H>.parquet
                        --> BigQuery pm_ml.risk_scores; email if reported risk is miscalibrated
    Sat 12:00 ET  --> Cloud Run job risk-backtest ------ every risk model at every horizon, in MLflow
    Sat 13:00 ET  --> Cloud Run job decision-backtest -- what each return model earns net of costs, in MLflow

  Dashboard "Volatility" tab (app/backend/vol.py) reads pm_lake + pm_ml through core/bq.py

  MLflow (Cloud Run "mlflow" + Neon Postgres + gs://portfolio-manager-lake-mlflow)
    experiment vol-forecast        one run per training job and horizon, a child run per model
    experiment vol-forecast-daily  one run per forecast job
    experiment vol-forecast-live   one run per scoring job (live QLIKE, champion vs EWMA)
    experiment risk-model          one run per risk-backtest (bias and realized risk per model and book)
    experiment risk-model-live     one run per risk-evaluate (calibration of the reported risk)
    experiment decision-backtest   one run per decision-backtest, a child run per horizon and policy
    model registry vol-har-h<H>    every trained version per horizon; alias champion = the one in use
                                   (vol-har: the 3-session model from before 2026-10-07)
```

Code: `core/volmodels.py` (the math, usable from notebooks), `core/engine/` (the portfolio engine and its risk backtest, see `portfolio-engine.md`), `core/bq.py` (BigQuery reads, shared by the jobs and the dashboard) and `pipeline/vol_pipeline/` (the jobs).
Infrastructure: `pipeline/gcp/ml.tf` (jobs, schedules, bucket, BigQuery tables, service accounts, alerts).

## The model

- **Target:** total variance over the holding window, sessions t+2 .. t+1+H for H in 1, 3, 5, 10 and 21 (decide after the close of t, trade at the close of t+1; `portfolio-engine.md`).
  Each horizon is trained, registered (`vol-har-h<H>`), promoted and scored on its own.
- **Daily variance:** Garman-Klass from the day's open, high, low and close, plus the squared overnight return.
- **Unknown days:** a day's variance is NaN when it cannot be measured, and every window touching it is NaN too.
  That covers zero-volume bars (halts, e.g. NBIS suspended Feb 2022 to Oct 2024), a break of more than a week, bad prints (a high or low more than e times beyond the open-close range, e.g. VRT's $3.7M high on 2020-08-24) and IPO days whose open is the offer price.
- **History start:** bars before a symbol's `history_start` in `pipeline/universe.csv` are dropped (SPAC shells before their merger, e.g. LCID before 2021-07-26).
- **Candidates:** EWMA (RiskMetrics, lambda 0.94) as the baseline; HAR (log variance on today, the past week and the past month) fit per stock, per stock shrunk toward its sector, or per sector.
- **Evaluation:** purged walk-forward from 2020-01-02, refitting every 21 sessions on rows whose target window ends before the test block starts.
  All candidates are scored with QLIKE on exactly the same rows.
- **Promotion:** see Evaluation below: the champion's configuration is kept unless a challenger is significantly better, and a new version becomes `champion` only if it beats EWMA significantly and passes sanity checks.
  Every version stays in the registry with its scores and the decision's reasons, so rolling back is moving the alias.

First run (data to 2026-10-02, 178 symbols, H = 3): HAR shrunk QLIKE 0.351 vs EWMA 0.399, 12% better.
Per horizon (dry run, 2026-10-07): 0.505 vs 0.557 (H = 1), 0.360 vs 0.409 (3), 0.321 vs 0.369 (5), 0.289 vs 0.340 (10), 0.304 vs 0.364 (21).
The largest remaining misses are earnings reactions (CRDO, CMG, SWKS) and LCID's 2021 SPAC run.
An earnings-calendar feature is the obvious next step.

## Watching it

**MLflow UI.** Start the proxy (it attaches your Google login) and open http://127.0.0.1:5055:

```bash
gcloud run services proxy mlflow --region=us-central1 --project=portfolio-manager-lake --port=5055
```

- *Experiments -> vol-forecast:* one row per training job (`train-<last session>`); expand it for the four model runs.
  Select the children and press *Compare* to see QLIKE side by side.
- *A child run -> Model metrics:* `qlike_by_year` is a chart over years; `qlike_by_sector/...` are per sector.
- *The parent run -> Artifacts:* `plots/qlike_by_sector.png`, `plots/forecast_vs_realized.png`, `scores.csv`, `coefficients.csv`, and the logged model.
  `code/` holds the exact code of that run (`vol_pipeline/train.py` and friends, `core/volmodels.py`), including uncommitted changes when it ran from the laptop.
  Tags say who ran it (`runner`: laptop or cloud-run, `cloud_run_execution`), from which file (`mlflow.source.name`) and which commit.
- *Models -> vol-har:* every version with its description and tags (pooling, QLIKE, data end); the `@champion` badge marks the one forecasting.
- *Experiments -> vol-forecast-daily:* one run per day with `forecasts.csv`, the model version used, and any skipped symbols.

**Google Cloud console** (project portfolio-manager-lake):

| What | Where |
|---|---|
| Jobs, executions, per-execution logs | [Cloud Run -> Jobs](https://console.cloud.google.com/run/jobs?project=portfolio-manager-lake) |
| Schedules, last run, "Force run" | [Cloud Scheduler](https://console.cloud.google.com/cloudscheduler?project=portfolio-manager-lake) |
| Forecast table | [BigQuery](https://console.cloud.google.com/bigquery?project=portfolio-manager-lake) -> pm_ml -> forecasts |
| Forecast files | [gs://portfolio-manager-lake-ml](https://console.cloud.google.com/storage/browser/portfolio-manager-lake-ml?project=portfolio-manager-lake) |
| MLflow model files | [gs://portfolio-manager-lake-mlflow](https://console.cloud.google.com/storage/browser/portfolio-manager-lake-mlflow?project=portfolio-manager-lake) |
| Image builds and images | [Cloud Build](https://console.cloud.google.com/cloud-build/builds;region=us-central1?project=portfolio-manager-lake), [Artifact Registry](https://console.cloud.google.com/artifacts/docker/portfolio-manager-lake/us-central1/containers?project=portfolio-manager-lake) |
| All job logs | [Logs Explorer](https://console.cloud.google.com/logs/query;query=resource.type%3D%22cloud_run_job%22?project=portfolio-manager-lake) |

**Terminal:**

```bash
P="--project=portfolio-manager-lake --region=us-central1"
gcloud run jobs execute vol-forecast $P --wait          # run a job now (vol-train the same way)
gcloud run jobs executions list --job=vol-forecast $P   # history
gcloud logging read 'resource.type="cloud_run_job" AND resource.labels.job_name="vol-forecast"' \
  --project=portfolio-manager-lake --limit=30 --format='value(timestamp,textPayload)'
bq query --project_id=portfolio-manager-lake --nouse_legacy_sql \
  'SELECT symbol, ROUND(forecast_vol, 3) AS vol, model_version FROM pm_ml.forecasts
   WHERE dt = (SELECT MAX(dt) FROM pm_ml.forecasts) ORDER BY vol DESC LIMIT 20'
```

A failed execution (after its one retry) emails yp1170@nyu.edu, the same single address as every other alert.

## Evaluation

**At training time** (`pipeline/vol_pipeline/assess.py`, math in `core/voleval.py`), on the purged walk-forward rows every model shares:

| Question | Measure |
|---|---|
| How wrong? | QLIKE overall, per sector, per year |
| Better than EWMA, or luck? | Diebold-Mariano test: losses averaged across symbols per session, Newey-West errors with at least 2 lags because consecutive 3-session targets overlap; one-sided p-value |
| Calibrated? | Mincer-Zarnowitz regression of log realized on log forecast (slope 1 is ideal); mean realized/forecast ratio (1 = unbiased) and a calibration plot by forecast decile |
| Useful for sizing? | If positions were sized to the forecast: typical miss between realized and forecast vol, and the share of windows where realized vol exceeded the forecast by 1.5x or more |
| Where does it fail? | QLIKE in calm / normal / stressed markets (terciles of market-wide vol at forecast time), for young listings, and inside vs outside earnings windows (from the earnings calendar's start, January 2025) |

The parent run carries `evaluation.html` (open it in the run's Artifacts), `evaluation.csv` and `plots/calibration.png`; each model's child run has the same numbers as metrics (`dm/`, `calibration/`, `sizing/`, `qlike_slice/`).

**Promotion rule:**
1. The best HAR replaces the champion's configuration only if it is significantly better (DM p < 0.05); otherwise the champion's configuration is refit, so near-ties don't flip the model back and forth.
2. The refit becomes `@champion` only if it beats EWMA with DM p < 0.05.
3. ...and passes sanity checks: finite coefficients, plausible persistence and smearing, forecast vols between 0.5% and 500%.

The decision and its reasons are tags on the run (`decision`, `decision_reasons`) and on the model version.

**Live** (`pipeline/vol_pipeline/evaluate.py`, job `vol-evaluate`, Tue-Sat 09:30 ET): every published forecast whose window has closed is graded with the realized variance computed exactly as in training.
Scores go to `pm_ml.forecast_scores` (one file per forecast session, written once; the newest 5 are rewritten in case a bar was corrected) and the Volatility tab charts them.
Over the last 20 scored sessions, the champion is compared with EWMA on the same symbols and sessions; if it is worse and EWMA is better with DM p < 0.10 (after at least 10 sessions), the job logs a structured `vol_champion_degraded` warning and Cloud Monitoring emails yp1170@nyu.edu (at most once a day).
Nothing is rolled back automatically. To roll back after looking at the evidence:

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5055")
mlflow.MlflowClient().set_registered_model_alias("vol-har-h3", "champion", "<version>")
```

The next morning's forecast uses that version.

## Published tables

- **`pm_ml.forecasts`:** one file per session (`dt=`), rewritten if the job runs again that day.
  Each symbol has two rows: the champion (`variant` = its pooling, e.g. `har_shrunk`, with `model_name`/`model_version` from the registry) and the EWMA baseline (`variant` = `ewma`).
  The EWMA is computed exactly as in the backtest, from 400 days of bars.
- **`pm_ml.backtest`:** the latest training run's walk-forward forecasts for every candidate, with the realized `target_var`, one row per symbol, session and model.
  The same file is kept as that run's MLflow artifact `backtest/predictions.parquet`.
- **`pm_ml.forecast_scores`:** each published forecast once its window has closed: `target_var` (realized), `qlike`, and whether an earnings reaction fell in the window.
- **`pm_ml.risk_scores`:** the engine's reported risk graded once each holding window closed: per decision session, horizon and reference book, the model's variance (`predicted`), the flat-correlation check (`flat`), what the engine reports (`reported`, the larger) and the realized simple return.
- **Schema changes:** `FORECASTS_SCHEMA` and `BACKTEST_SCHEMA` in `pipeline/vol_pipeline/settings.py` generate the BigQuery schemas (`python pipeline/gcp/schemas.py`, then `terraform apply`).
  BigQuery reads a column that an older file lacks as NULL, so adding a column never breaks a query, but older rows need a backfill if anything relies on the new column.

**Portfolio risk** (`pipeline/vol_pipeline/risk.py`; findings in `portfolio-engine.md`, section 9).
`risk-evaluate` (Tue-Sat 10:00 ET) replays the engine's default risk model (HAR shrunk vols × QIS correlations) for every session since 2025 once its window has closed, at every horizon, on reference books (minimum variance, equal weight, discretionary-style and random books), and writes `pm_ml.risk_scores`.
Over the last 126 sessions, if the whole 90% interval of realized over reported variance for the discretionary-style books lies above 1.5 or below 0.67, it logs `risk_model_miscalibrated` and Cloud Monitoring emails yp1170@nyu.edu.
`risk-backtest` (Saturday 12:00 ET) compares every risk model since 2020 and logs bias, realized risk and paired tests to MLflow experiment `risk-model`; the tag `challengers` names any model that builds significantly lower-risk minimum-variance books than the default.

**Return models** (`pipeline/vol_pipeline/decisions.py`; findings in `portfolio-engine.md`, section 10).
`decision-backtest` (Saturday 13:00 ET) replays every policy in `core.engine.decisions.default_grid` at H = 3, 5, 10 and 21 since 2020, net of spreads and borrow, with a child run per policy (summary metrics and `nav.csv`).
The parent run's `comparisons.csv` tests each return model against the same limits without it (or cash, for market-neutral books), and its `evidence` tag lists the comparisons that hold at p < 0.05.
Nothing changes on its own.

## Dashboard: the Volatility tab

`portfolio-manager start`, then the **Volatility** tab.
The horizon picker (1, 3, 5, 10 or 21 sessions) switches every number below to that horizon's champion and window.

- **Summary strip:** the latest bars and forecast session, the champion version, backtest QLIKE (champion vs EWMA) and live QLIKE once published forecasts have been realized.
- **Trading universe** (the `pm_lake.universe` catalog, indexes excluded): your position weight (negative for shorts), the champion's and EWMA's forecasts for the holding window, realized vol of the last session and the past month, and the forecast's change versus the past month.
  Sort by any column, filter by sector or search, or show held names only.
- **Ticker detail:** the chart plots each forecast at the session it was made, against what its window turned out to be (parchment line).
  Lines are the backtest (each point from a model fit only on earlier data); dots are forecasts published live; the dashed line marks where live forecasts begin.
  Toggle models (with each model's QLIKE on that ticker), daily realized vol and the date range.
  The table below lists the last 10 sessions: forecast (live or backtest), EWMA, realized, and the error.

Data comes from BigQuery with your `.env` credentials and is cached for 30 minutes; **Reload data** refreshes it.
If the credentials are missing or expired, the tab says so and how to fix it.
Held names that are not in the universe are listed under the table; add them to `pipeline/universe.csv` to start collecting their data.

## Running from the laptop

With the proxy running, the same code logs to the same MLflow server and reads the same BigQuery tables:

```bash
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.train                    # registers a version
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.train --no-register      # experiment only
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.forecast --out ./forecasts   # local files
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.risk score --out ./risk_scores
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.risk backtest --horizons 3   # logs to risk-model
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.decisions --horizons 5        # logs to decision-backtest
```

From a notebook:

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5055")
model = mlflow.pyfunc.load_model("models:/vol-har-h3@champion")
model.predict(daily_bars)   # symbol, date, open, high, low, close, volume -> one row per symbol
```

Model files are read from GCS with the credentials in `.env` (`GOOGLE_APPLICATION_CREDENTIALS`).

## Reproducing a run

Every run carries a tag `data.<table>` for each table it read (`data.bars_1d`, `data.universe`, and for the engine's jobs also `data.dividends` and `data.quotes`): the version it used (`docs/data-pipeline.md`, Versions and changes).
Every job takes `--data-as-of` with one of those values (or a day), and then reads exactly that data:

```bash
python -m vol_pipeline.train --data-as-of 2026-10-12T212939Z --no-register --backtest-dir ''
```

The image tag is the commit, and the run's `mlflow.source.git.commit` tag names it, so code and data together pin a result.
Before the first snapshot existed (2026-09-26) reads fall back to the live table and say `live`.

## Changing things

- **Model or job code:** change `core/volmodels.py` or `pipeline/vol_pipeline/`, run `pytest`, commit, then build an image tagged with the commit and point the jobs at it:

  ```bash
  gcloud builds submit . --config=pipeline/vol_pipeline/cloudbuild.yaml --region=us-central1 \
    --project=portfolio-manager-lake --substitutions=_TAG=$(git rev-parse --short HEAD)
  # set vol_pipeline_image_tag in pipeline/gcp/ml.tf to that tag, then:
  cd pipeline/gcp && export GOOGLE_OAUTH_ACCESS_TOKEN=$(gcloud auth print-access-token) && terraform apply
  ```

  Each registered version carries its own copy of `volmodels.py`, so older versions keep predicting the way they were trained.
- **Forecast columns:** edit `FORECASTS_SCHEMA` in `pipeline/vol_pipeline/settings.py`, run `python pipeline/gcp/schemas.py`, apply.
- **Roll back a champion:** in the UI (Models -> vol-har-h<H> -> version -> aliases) or `mlflow.MlflowClient().set_registered_model_alias("vol-har-h3", "champion", "<version>")`.
- **Schedules:** `local.vol_jobs` in `pipeline/gcp/ml.tf` (cron in America/New_York).
- **Library versions:** the image installs `pipeline/vol_pipeline/requirements.txt`, pinned to `uv.lock`; keep them in step when upgrading.

## Timing and cost

Cloud Run takes about 2.5 minutes to start a job's container here, whatever the job does (measured with a no-op command; jobs only run on the gen2 environment).
So a training run takes about 6.5 minutes (2.5 start, 2.5 walk-forward on 2 vCPUs, the rest loading and logging) and a forecast about 3.5 minutes for 15 seconds of work.
The same training takes about 75 seconds on the laptop.

With the risk jobs and five-horizon training it stays inside the free tiers: roughly 90,000 vCPU-seconds of Cloud Run jobs a month (the free tier is 180,000) and well under 1 GB of BigQuery reads a day.
Five Cloud Scheduler jobs cost $0.20 a month (three are free).
The project's $5 budget alert covers it.
