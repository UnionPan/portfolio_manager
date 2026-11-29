# ML pipeline: training on GCP, serving in the dashboard

The data stays on AWS (collectors, S3, Athena; see `data-pipeline.md`).
A daily copy lands in GCP, where one scheduled job trains the volatility models.
The dashboard serves the trained models itself; nothing publishes forecasts.

```
AWS lake (S3) --daily 12:30 UTC--> gs://portfolio-manager-lake-mirror --> BigQuery pm_lake.bars_1d
                                                                              |
  Cloud Scheduler                                                             |
    Sat 10:00 ET  --> Cloud Run job vol-train ----------- reads --------------+
                        every horizon stacked: walk-forward EWMA vs HAR, log to MLflow,
                        register vol-har vN, move its @champion if it beats EWMA,
                        keep the walk-forward forecasts with the run (backtest/predictions.parquet)

  MLflow (Cloud Run "mlflow" + Neon Postgres + gs://portfolio-manager-lake-mlflow)
    experiment vol-forecast        one run per training job, a child run per model
    model registry vol-har         one model for every horizon; alias champion = the version in use

  Dashboard (app/backend/serving.py): loads @champion, caches its files per version in
    data/cache/models/, predicts each horizon on request; the Volatility tab shows today's forecasts
    and the champion's training backtest, the engine uses them as its "champion" volatility model
```

Code: `core/volmodels.py` (the math, usable from notebooks), `pipeline/vol_pipeline/` (the training job), `app/backend/serving.py` (serving) and `core/bq.py` (BigQuery reads).
Infrastructure: `pipeline/gcp/ml.tf` (the job, its schedule, service accounts, the failure alert).

## The model

- **Target:** total variance over the holding window, sessions t+2 .. t+1+H for H in 1, 3, 5, 10 and 21 (decide after the close of t, trade at the close of t+1; `portfolio-engine.md`).
- **One model for every horizon:** the rows of all five horizons are stacked (`har_panel`), and the registered model `vol-har` takes the horizon when it predicts (`params={"horizon": H}`).
  Every coefficient has its own value per horizon, which makes the stacked regression exactly the five per-horizon regressions (a test checks this to floating-point precision).
  Between two trained horizons, say H = 7, the coefficients are interpolated in log(H).
  Inputs shared by all horizons (sector, macro, earnings) can now be added as single terms estimated from every horizon's rows.
- **Daily variance:** Garman-Klass from the day's open, high, low and close, plus the squared overnight return.
- **Unknown days:** a day's variance is NaN when it cannot be measured, and every window touching it is NaN too.
  That covers zero-volume bars (halts, e.g. NBIS suspended Feb 2022 to Oct 2024), a break of more than a week, bad prints (a high or low more than e times beyond the open-close range, e.g. VRT's $3.7M high on 2020-08-24) and IPO days whose open is the offer price.
- **History start:** bars before a symbol's `history_start` in `pipeline/universe.csv` are dropped (SPAC shells before their merger, e.g. LCID before 2021-07-26).
- **Candidates:** EWMA (RiskMetrics, lambda 0.94) as the baseline; HAR (log variance on today, the past week and the past month) fit per stock shrunk toward its sector, or per sector.
- **Evaluation:** purged walk-forward from 2020-01-02, refitting every 21 sessions.
  Each training row is purged by its own target window: a 1-session row trains up to two sessions before the test block, a 21-session row up to 22 before, so stacking costs no horizon any training data.
  All candidates are scored with QLIKE on exactly the same rows.
- **Promotion:** see Evaluation below: the champion's configuration is kept unless a challenger is significantly better, and a new version becomes `champion` only if it beats EWMA significantly over all horizons, is not significantly worse than EWMA at any one horizon, and passes sanity checks.
  Every version stays in the registry with its scores and the decision's reasons, so rolling back is moving the alias.

First run (data to 2026-10-02, 178 symbols, H = 3): HAR shrunk QLIKE 0.351 vs EWMA 0.399, 12% better.
Per horizon (dry run, 2026-10-07): 0.505 vs 0.557 (H = 1), 0.360 vs 0.409 (3), 0.321 vs 0.369 (5), 0.289 vs 0.340 (10), 0.304 vs 0.364 (21).
The largest remaining misses are earnings reactions (CRDO, CMG, SWKS) and LCID's 2021 SPAC run.
An earnings-calendar feature is the obvious next step.

## Watching it

**MLflow UI.** Start the proxy (it attaches your Google login) and open http://127.0.0.1:5055.
`just up` starts it with the dashboard; `just mlflow` starts only the proxy.

The proxy signs in with its own copy of your Google login, in `~/.config/gcloud-portfolio-manager` (`PM_MLFLOW_GCLOUD` moves it).
Run `just mlflow-login` once to create it: a browser opens, and you pick your GCP account.
It is kept apart from gcloud's usual login because Cloud Run accepts only a login issued to gcloud itself.
Other Google tools can swap their own login into the usual folder: on 2026-11-29 the Google Antigravity editor plugin did, and every request got 401 "The access token could not be verified".
By hand, the proxy is:

```bash
CLOUDSDK_CONFIG=~/.config/gcloud-portfolio-manager \
  gcloud run services proxy mlflow --region=us-central1 --project=portfolio-manager-lake --port=5055
```

- *Experiments -> vol-forecast:* one row per training job (`train-<last session>`); expand it for the two HAR runs.
  EWMA is a moving average with nothing to fit, so it has no run: its scores are the parent's `qlike_ewma...` metrics, next to the chosen model's.
  The parent's *Datasets* are the tables it read (`bars_1d`, `universe`, `earnings`, each with its data version).
  Select the children and press *Compare* to see QLIKE side by side.
- *A HAR child run -> Model metrics:* `qlike` is the average over horizons, `qlike_by_horizon/h<H>` each horizon, `qlike_by_year` a chart over years, `qlike_by_sector/...` per sector.
- *The parent run -> Artifacts:* `evaluation.html` (with a QLIKE table per horizon), `plots/qlike_by_sector.png`, `plots/forecast_vs_realized_h3.png`, `scores.csv`, `coefficients.csv` (a row per symbol and horizon), and `backtest/predictions.parquet` (every model's walk-forward forecasts, EWMA's included).
  `code/` holds the exact code of that run (`vol_pipeline/train.py` and friends, `core/volmodels.py`), including uncommitted changes when it ran from the laptop.
  Tags say who ran it (`runner`: laptop or cloud-run, `cloud_run_execution`), from which file (`mlflow.source.name`) and which commit.
- *The experiment's Models tab:* the logged model `vol-har` of each run, with its files (artifacts), parameters, and its scores linked to the `bars_1d` dataset it was trained on.
- *Models -> vol-har:* every registered version with its description and tags (pooling, horizons, QLIKE, data end); the `@champion` badge marks the one served.

**Google Cloud console** (project portfolio-manager-lake):

| What | Where |
|---|---|
| Jobs, executions, per-execution logs | [Cloud Run -> Jobs](https://console.cloud.google.com/run/jobs?project=portfolio-manager-lake) |
| Schedules, last run, "Force run" | [Cloud Scheduler](https://console.cloud.google.com/cloudscheduler?project=portfolio-manager-lake) |
| MLflow model files | [gs://portfolio-manager-lake-mlflow](https://console.cloud.google.com/storage/browser/portfolio-manager-lake-mlflow?project=portfolio-manager-lake) |
| Image builds and images | [Cloud Build](https://console.cloud.google.com/cloud-build/builds;region=us-central1?project=portfolio-manager-lake), [Artifact Registry](https://console.cloud.google.com/artifacts/docker/portfolio-manager-lake/us-central1/containers?project=portfolio-manager-lake) |
| All job logs | [Logs Explorer](https://console.cloud.google.com/logs/query;query=resource.type%3D%22cloud_run_job%22?project=portfolio-manager-lake) |

**Terminal:**

```bash
P="--project=portfolio-manager-lake --region=us-central1"
gcloud run jobs execute vol-train $P --wait          # train now instead of Saturday
gcloud run jobs executions list --job=vol-train $P   # history
gcloud logging read 'resource.type="cloud_run_job" AND resource.labels.job_name="vol-train"' \
  --project=portfolio-manager-lake --limit=30 --format='value(timestamp,textPayload)'
```

A failed execution (after its one retry) emails the GCP project's single alert address (`alert_email` in `pipeline/gcp/terraform.tfvars`), the same one as the budget and mirror alerts.

## Evaluation

**At training time** (`pipeline/vol_pipeline/assess.py`, math in `core/voleval.py`), on the purged walk-forward rows every model shares:

| Question | Measure |
|---|---|
| How wrong? | QLIKE per horizon and averaged over horizons, per sector, per year |
| Better than EWMA, or luck? | Diebold-Mariano test: losses averaged across symbols (and, for the overall test, horizons) per session, Newey-West errors with at least H - 1 lags because consecutive H-session targets overlap; one-sided p-value |
| Calibrated? | Mincer-Zarnowitz regression of log realized on log forecast (slope 1 is ideal); mean realized/forecast ratio (1 = unbiased) and a calibration plot by forecast decile |
| Useful for sizing? | If positions were sized to the forecast: typical miss between realized and forecast vol, and the share of windows where realized vol exceeded the forecast by 1.5x or more |
| Where does it fail? | QLIKE in calm / normal / stressed markets (terciles of market-wide vol at forecast time), for young listings, and inside vs outside earnings windows (from the earnings calendar's start, January 2025) |

The parent run carries `evaluation.html` (open it in the run's Artifacts), `evaluation.csv` and `plots/calibration_h3.png`; each model's child run has the same numbers as metrics (`dm/`, `calibration/`, `sizing/`, `qlike_slice/`), averaged over horizons.

**Promotion rule:**
1. The best HAR (lowest QLIKE averaged over horizons) replaces the champion's configuration only if it is significantly better (DM p < 0.05); otherwise the champion's configuration is refit, so near-ties don't flip the model back and forth.
2. The refit becomes `@champion` only if it beats EWMA over all horizons with DM p < 0.05,
3. EWMA is not significantly better at any single horizon,
4. and it passes sanity checks at every horizon: finite coefficients, plausible persistence and smearing, forecast vols between 0.5% and 500%.

The decision and its reasons are tags on the run (`decision`, `decision_reasons`) and on the model version.

**Rolling back.** Moving the alias is all it takes; the dashboard picks it up within 30 minutes:

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5055")
mlflow.MlflowClient().set_registered_model_alias("vol-har", "champion", "<version>")
```

## Dashboard: serving and the Volatility tab

**Serving** (`app/backend/serving.py`).
The backend resolves `vol-har@champion` to a version, downloads that version's files once into `data/cache/models/vol-har/v<version>/` (straight from GCS) and loads it as an MLflow pyfunc, so any model training registers can be served the same way.
It asks the model for each horizon in turn, giving it the last 60 sessions of bars.
It checks the alias again every 30 minutes: a promotion or a rollback reaches the dashboard without a restart.
If MLflow can't be reached it serves the last version it loaded, from the cache, and the tab says so.
It finds MLflow through the proxy on 127.0.0.1:5055 when that is running, else the Cloud Run service with an identity token from MLflow's own login (the usual gcloud login until `just mlflow-login` has run).

**The Volatility tab.** `portfolio-manager start`, then **Volatility**.
The horizon picker (1, 3, 5, 10 or 21 sessions) switches every number below to that horizon's forecasts and window.

- **Summary strip:** the latest bars and forecast session, the champion version served (and whether from the cache), backtest QLIKE (champion vs EWMA).
- **Trading universe** (the `pm_lake.universe` catalog, indexes excluded): your position weight (negative for shorts), the champion's and EWMA's forecasts for the holding window, realized vol of the last session and the past month, and the forecast's change versus the past month.
- **Ticker detail:** each forecast plotted at the session it was made, against what its window turned out to be (parchment line).
  Lines are the champion's training backtest (each point from a model fit only on earlier data); the dot is today's forecast, served.

Bars come from BigQuery with your `.env` credentials; everything is cached for 30 minutes, and **Reload data** refreshes it.

## Running from the laptop

With the proxy running, the same code logs to the same MLflow server and reads the same BigQuery tables:

```bash
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.train                    # registers a version
PYTHONPATH=.:pipeline .venv/bin/python -m vol_pipeline.train --no-register      # experiment only
```

From a notebook:

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5055")
model = mlflow.pyfunc.load_model("models:/vol-har@champion")
model.predict(daily_bars, params={"horizon": 5})   # symbol, date, open, high, low, close, volume -> one row per symbol
```

Model files are read from GCS with the credentials in `.env` (`GOOGLE_APPLICATION_CREDENTIALS`).

## Reproducing a run

Every run carries tags saying what it read: `data.read_at` (when, UTC), `data.end` (the newest bar), and `data.<table>` for each table (`live`, or the `history/` copy it read; `docs/data-pipeline.md`, Versions and changes).
Every job takes them back:

```bash
python -m vol_pipeline.train --data-as-of 2026-10-13T140211Z --data-end 2026-10-09 --no-register
```

That reads the tables as they were at that time (a `history/` copy if a later rewrite changed past rows, else the live table) through the same last bar.
The image tag is the commit, and the run's `mlflow.source.git.commit` tag names it, so code and data together pin a result.

## Changing things

- **Model or job code:** change `core/volmodels.py` or `pipeline/vol_pipeline/`, commit, then run `just ml-release`.
  It runs the checks, refuses if `core/` or `pipeline/vol_pipeline/` has uncommitted changes, builds the image with Cloud Build tagged with the commit, sets that tag in `pipeline/gcp/images.auto.tfvars`, and applies (Terraform shows the plan and asks).
  Commit `images.auto.tfvars` afterwards, so the repository names the image the jobs run.

  Each registered version carries its own copy of `volmodels.py`, so older versions keep predicting the way they were trained.
- **Roll back a champion:** in the UI (Models -> vol-har -> version -> aliases) or `mlflow.MlflowClient().set_registered_model_alias("vol-har", "champion", "<version>")`.
- **Schedule:** `local.vol_jobs` in `pipeline/gcp/ml.tf` (cron in America/New_York).
- **Library versions:** the image installs `pipeline/vol_pipeline/requirements.txt`, pinned to `uv.lock`; keep them in step when upgrading.

## Timing and cost

Cloud Run takes about 2.5 minutes to start a job's container here, whatever the job does.
A training run takes about 6.5 minutes per horizon on 2 vCPUs (about 75 seconds on the laptop).
One weekly job stays far inside the free tiers; serving costs nothing beyond the dashboard's own machine.
