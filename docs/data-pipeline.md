# Market-data pipeline

A small serverless pipeline in AWS collects market data for a fixed universe every trading day and stores it as Parquet in S3.
You query it from notebooks with SQL, either remotely on Athena or locally with DuckDB over a synced mirror.
It costs well under a dollar a month.

```
EventBridge Scheduler (America/New_York)
  08:00 daily          token_keeper    renew the Robinhood session if < 2 days left; check the last
                                       session landed and is complete
  every 5 min, RTH     collect_quotes  bid/ask/last for the universe
  16:30 weekdays       end_of_day      1-minute bars (stocks, ETFs, VIX/SPX/NDX); merge quotes; universe
  07:00 Tue-Sat        daily_history   official daily bars since 2016 through the previous session
                                       (rewritten); earnings snapshot
  18:00 weekdays       macro           FRED series with every vintage
  06:30 Tue-Sat        dividends       cash dividends since 2016 (Yahoo)
  Sat 05:00            fundamentals    every XBRL fact in the stocks' SEC filings (append-only)
  06:45 Tue-Sat        insider_trades  SEC Form 4 filings of the past week (append-only)
  07:15 Tue-Sat        short_interest  FINRA short interest, the last 120 days refetched
  18:15 weekdays       analyst_ratings ratings and price targets, a daily snapshot (Robinhood)
  Mon 07:00            account_snapshot the account's positions, cash and maintenance ratios for the
                                       weekly risk check (overwritten, no history)
          |
          v
S3  s3://pm-data-<account>-<region>/          Glue catalog pm_lake (partition projection)
      bars_1m/dt=YYYY-MM-DD/bars.parquet   <-  Athena workgroup pm (1 GB scan cap per query)
      quotes/dt=YYYY-MM-DD/quotes.parquet
      bars_1d/bars_1d.parquet
      earnings/dt=YYYY-MM-DD/earnings.parquet
      macro_daily/<SERIES>.parquet
      universe/universe.parquet
      dividends/dividends.parquet
      fundamentals/fundamentals.parquet
      insider_trades/insider_trades.parquet
      short_interest/short_interest.parquet
      analyst_ratings/dt=YYYY-MM-DD/analyst_ratings.parquet
      account/latest.json                     (not a table: one file, overwritten; docs/risk.md)
          |
          v
Laptop: core/store.py   store.sql(...) -> Athena      store.sync() + store.duck() -> DuckDB
```

Failures and the budget notify one SNS topic whose only subscriber is the email address in `pipeline/cdk.json` (`alert_email`).

## Where things live

| Path | What |
|---|---|
| `pipeline/universe.csv` | The collection universe: symbol, name, asset class, FactSet sector and industry (filled by `scripts/classify_universe.py`), and why it is included. |
| `pipeline/pm_pipeline/` | The Lambda code (Robinhood client, collectors, FRED, lake layout, handlers). Standard library plus pyarrow and boto3. |
| `pipeline/data_stack.py`, `pipeline/app.py` | The CDK stack. |
| `scripts/pipeline_setup.py` | Stores the Robinhood session and FRED key in SSM Parameter Store. |
| `core/store.py` | Reading the lake from notebooks. |
| `core/volatility.py` | Realized variance from minute bars, and the HAR-RV dataset. |
| `notebooks/06_data_lake.ipynb` | Tutorial. |

## Data

All timestamps are UTC with millisecond precision.
`dt` is the US/Eastern trading date.

**`bars_1m`**: one row per symbol per minute of the regular session (09:30 to 16:00 ET).
Prices are raw, as traded that day (not split-adjusted), and `ts` is the start of the bar.
Minutes without a trade have no row, so thinly traded names have fewer than 390 bars a day.
Indexes (VIX, SPX, NDX) are included with `asset_class = 'index'` and `volume = 0`.
Robinhood keeps about six weeks of minute history (the lake starts on 2026-08-14).

**Minute-bar volume is not the day's volume.**
It leaves out the opening and closing auctions and off-exchange prints, so it adds up to roughly 30-45% of the official daily volume, and the share moves from day to day.
The last minute's close is also not the official close (the closing auction prints after it).
Use minute bars for intraday prices and `bars_1d` for daily closes and volume.

**`bars_1d`**: official daily bars for every name since 2016-01-04: the closing-auction close and consolidated volume (they match the exchanges' figures exactly), split-adjusted.
The whole table is re-fetched and rewritten every morning, so a future split is applied to the full history automatically.
It runs at 07:00 ET the next morning because Robinhood publishes a day's daily bar some time after that evening (it was still missing at 17:00).
If the previous session's bar is still missing at 07:00, the job saves everything else and fails with `DailyBarsNotPublishedError`; re-invoke `pm-daily-history` later that morning.
A bar for a session still in progress is never stored.
Index rows (VIX, SPX, NDX) are unadjusted values with `volume = 0`.
The job refuses to replace the table with one under 90% of its previous size, so a partial response from Robinhood can never truncate the history.

**`earnings`**: report date, timing (`am` before the open, `pm` after the close), whether the date is confirmed, and EPS estimate and actual.
Each `dt` partition is a snapshot of what was known that day: the calendar from the past week through the next 31 days.
The first run also stores each stock's trailing eight quarters.
`store.earnings(as_of=...)` returns every report as it was known on that date, so features never use a date that was announced later.

**`quotes`**: bid, ask and last trade for every stock and ETF, every 5 minutes during the regular session.
Snapshot files are merged into one file per day at 16:30.
`snapshot_ts` is the scheduled 5-minute slot, for grouping; `observed_at` is when the quote was actually fetched (about 40 seconds later), which is the time the data is known as of.
Use `observed_at` for point-in-time joins and for staleness (`observed_at - last_trade_ts`).
It is null in snapshots taken before 2026-09-28 12:20 ET, when the column was added.
There is no history to download later: a missed snapshot is gone.

**`macro_daily`**: FRED observations with every vintage.
`realtime_start` and `realtime_end` bound the days each value was the published one, so `store.macro(as_of=...)` returns only what was known on that date.
Series are listed in `pipeline/pm_pipeline/fred.py`.
A series FRED fails to return keeps its previous file, and the job only fails (so the alarm emails) once a series has gone 3 weekday runs without an update; a FRED outage of a day or two passes quietly.

**`universe`**: the latest copy of `universe.csv`.
Its `sector` and `industry` are FactSet's classification as Robinhood reports it (for example Transportation / Other Transportation for Uber, Electronic Technology / Semiconductors for NVIDIA), never typed by hand: after adding names, run `python scripts/classify_universe.py`.
Funds are "Miscellaneous / Investment Trusts Or Mutual Funds" and indexes have none, so tell ETFs apart by `asset_class`.
`theme` is the curated grouping the dashboard shows, one per stock, defined in `docs/themes.md`.

### Filings and alt data (for return research)

These four tables feed the return and covariance research, and each is point-in-time: a value only counts from the day it became public.
The SEC and FINRA sources are free and need no key; SEC requests carry a User-Agent naming `alert_email`, and stay under SEC's 10 requests a second.

**`fundamentals`**: every XBRL fact in the stocks' SEC filings (10-K, 10-Q, 20-F, 6-K and amendments), from SEC's companyfacts API, one row per fact and filing.
`filed` is the day the filing became public, `accession` the filing, and `period_start`/`period_end` the period the number covers (no start for balances).
A number repeated in later filings (last year's revenue in this year's 10-K) appears once per filing, and a restatement arrives as a new filing, so "as known on day t" is the first value filed by t.
The table is append-only by filing: rows already stored are never changed, so it needs no `history/` copies.
Foreign issuers report under `ifrs-full` (TSM), the rest under `us-gaap`.
The weekly run fetches every company's whole history (about 0.5 s each), so the first run is the backfill; the table is about 20 MB.

**`insider_trades`**: the non-derivative transactions of Form 4 filings about the stocks (officers, directors and 10% owners): transaction code (`P` open-market buy, `S` sale, `A` award, `M` option exercise, `F` tax withholding...), shares, price, shares owned after, owner and relationship, and since 2023 whether a 10b5-1 plan covered it.
`filing_date` is the day the filing became public; `line` is the transaction's position in the filing.
The daily run reads each company's filing list and adds the Form 4s of the past week it doesn't have.
History comes from SEC's quarterly bulk files: invoke `pm-insider-trades` with `{"quarters": ["2016q1"]}`, one quarter per call (`source = 'sec-dataset'`).
Append-only by filing, like `fundamentals`.

**`short_interest`**: FINRA's consolidated short interest for the stocks and ETFs, twice a month since December 2017: shares short, average daily volume and days to cover per settlement date.
A settlement date's figures are published about a week later, so research must lag them; FINRA occasionally revises a figure (`revision_flag`).
The nightly run refetches the last 120 days and rewrites the table, so a revision keeps the replaced table under `history/`.
Backfill with `{"start": "2017-01-01"}`.

**`analyst_ratings`**: buy/hold/sell counts and high/low/mean price targets for the stocks, one `dt` partition per weekday.
The provider only shows today's numbers, so this history starts on the first run; it can't be backfilled.

## Versions and changes

On a normal day the tables only gain rows, so a past read is the live table filtered by date: no per-day copies are kept.
The exceptions are what this section is about.
When a rewrite of `bars_1d`, `universe`, `dividends` or `short_interest` changes or removes rows that were already there (a split, a corrected bar, a vanished row), the table it replaced is kept, never overwritten, at `history/<table>/replaced=<UTC time>/<table>.parquet`.
Changes to `ingested_at`, `snapshot_date` or row order don't count.
The append-only tables (`bars_1m`, `quotes`, `earnings`, `analyst_ratings`) need nothing extra: a past partition never changes.
Neither do the filing tables (`fundamentals`, `insider_trades`), which only ever add filings.

Every `bars_1d` rewrite is also compared with the one it replaces (`pm_pipeline/audit.py`):

| Kind | Meaning | Kept in history/ | Alarm |
|---|---|---|---|
| added | new rows, normally the latest session | no | no |
| adjusted | a symbol's history rescaled by one factor (a split) | yes | no |
| revised | changes within the newest 3 sessions (late corrections) | yes | no |
| restated | other changes to past bars | yes | yes |
| removed | rows that disappeared | yes | yes |

When something is kept, the comparison goes to `audit/bars_1d/<replaced>.json`.
On an alarm the job has still saved the new table; the old one is in `history/` to compare or roll back to.
Over the 12 rewrites from 2026-09-27 to 10-10 every change was a new session's 181 rows, so `history/` should stay nearly empty.
The bucket also keeps overwritten objects for 30 days as a safety net.

The GCP mirror copies `history/`, and BigQuery reads it as `pm_lake.<table>_history` (filter on `replaced`).
`core.bq` readers take `as_of` (a UTC time): they read the copy that was live then if a later rewrite changed it, else the live table.

## Costs

| Item | Monthly |
|---|---|
| Lambda (about 2,000 short runs) | free tier |
| EventBridge Scheduler | free tier |
| S3 storage (about 0.5 GB per year of minute bars) and requests | a few cents |
| Athena ($5 per TB scanned, 10 MB minimum per query) | a few cents |
| CloudWatch alarms (4) and logs (30-day retention) | about $0.40 |
| SSM Parameter Store (standard tier) | free |

There is no NAT gateway, VPC, database server or public IP.
A budget of $10 a month filters on the `project=portfolio-manager` cost-allocation tag and alerts at $5 spent, $10 spent, and a forecast above $10.
AWS only allows activating a cost-allocation tag after it has seen the tag on a bill, up to a day after the first deploy; a daily schedule keeps re-activating it, so the budget starts counting on its own.

## Deploy

One-time, from the repository root:

```bash
uv sync --extra dev --extra pipeline            # CDK libraries, boto3, moto
aws login                                       # or any credentials for the target account
cd pipeline
npx aws-cdk@2 bootstrap                         # once per account/region
npx aws-cdk@2 deploy
cd ..
python scripts/pipeline_setup.py set-fred-key   # FRED_API_KEY from .env
python scripts/pipeline_setup.py login          # browser login to Robinhood
python scripts/pipeline_setup.py status
```

AWS then emails the alert address a subscription confirmation.
Click the link in it, or no alert will ever arrive.

Backfill the month Robinhood still has, then pull FRED:

```bash
aws lambda invoke --function-name pm-end-of-day --cli-binary-format raw-in-base64-out \
  --payload '{"backfill_days": 25}' /dev/stdout
aws lambda invoke --function-name pm-macro /dev/stdout
```

To change the universe, edit `pipeline/universe.csv` and deploy again.

After the first deploy, `just deploy-aws` previews the changes (`cdk diff`), asks, then deploys; `just deploy` runs the checks, then both clouds.
`just plan` previews both clouds without changing anything, and `just status` shows the alarms, the mirror, training, and when each lake table was last written.
Add names freely; avoid deleting ones you have collected, so their history keeps no gaps.

## Operations

**The token keeper alerts that the Robinhood session is gone.**
Run `python scripts/pipeline_setup.py login` and approve in the browser.
Robinhood rotates the refresh token on every renewal, so only the token keeper renews it, and it saves the new token before using it.

**A job failed.**
Logs are in CloudWatch under `/aws/lambda/pm-<job>`.
Every job is idempotent: re-invoke it, for example `{"dates": ["2026-09-25"]}` for `pm-end-of-day`.
`pm-daily-history` accepts `{"earnings_history": true}` to re-pull every stock's trailing eight quarters.

**What the morning check verifies.**
The token keeper checks the last completed session: at least 95% of stocks and ETFs have minute bars, SPY has at least 200 of them (a half-day has 210), quote snapshots cover at least 80% of the session, `bars_1d` has the session for at least 95% of names, and the newest earnings snapshot is not older than the session.
Any failure raises an error, which triggers the alarm email.

**Checking a job without writing data.**
`pm-collect-quotes` accepts `{"force": true, "dry_run": true}`.

**Tearing it down.**
`npx aws-cdk@2 destroy` removes everything except the S3 bucket, which is retained so the data survives.
Delete the two SSM parameters (`/pm/robinhood/oauth`, `/pm/fred/api_key`) by hand.

## Reading the data

```python
from core import store, volatility

store.sync()                                     # incremental mirror into data/lake/
bars = store.bars(["AMD", "NVDA"], start="2026-09-01")
daily = store.daily_bars(["AMD"], start="2016-01-01")    # official closes and volume
earnings = store.earnings(as_of="2026-09-01")    # report dates as known then
rv = volatility.realized_variance(bars, daily=store.daily_bars(["AMD", "NVDA"]))   # per symbol-day; overnight gaps split-adjusted
ds = volatility.har_dataset(rv, horizon=3)       # HAR features + 3-day forward variance

store.sql("""
    SELECT dt, symbol, max(high) - min(low) AS range
    FROM bars_1m WHERE dt >= DATE '2026-09-01' AND symbol IN ('AMD', 'NVDA')
    GROUP BY 1, 2 ORDER BY 1, 2
""")
```

Always filter `bars_1m` and `quotes` on `dt` in Athena: it limits both the partitions listed and the bytes billed.
`store.sql` results carry `df.attrs["athena"]` with MB scanned and cost.

`core.store` finds the bucket, database and workgroup from the deployed stack's outputs.
Set `PM_LAKE_BUCKET`, `PM_LAKE_DATABASE` and `PM_LAKE_WORKGROUP` in `.env` to skip that lookup, and `AWS_PROFILE` to use a non-default profile.

## GCP mirror

An identical copy of the lake lives in GCP for ML work, with AWS kept as the source of truth (collectors and debugging stay on AWS).

```
S3 (AWS) --Google Storage Transfer, daily 12:30 UTC--> gs://portfolio-manager-lake-mirror
                                                          |
                                     BigQuery portfolio-manager-lake.pm_lake:
                                     the same six tables, as external tables over the same Parquet
```

12:30 UTC is 08:30 EDT / 07:30 EST, after the AWS jobs that complete the previous session.
The transfer is an exact mirror: files deleted in S3 (merged quote snapshots) are deleted in GCS too.

**No AWS keys in GCP.**
Storage Transfer assumes the AWS role `pm-gcp-transfer-reader` with its Google identity (web identity federation).
The role trusts only that one Google service agent (`gcp_transfer_subject_id` in `pipeline/cdk.json`) and can only list the bucket and read the six table prefixes.

**Costs.**
Outbound transfer from AWS is inside AWS's free 100 GB per month, Storage Transfer is free for agentless S3 transfers, GCS storage is about $0.02 per GB-month, and BigQuery's free tier covers 10 GB of storage and 1 TB of queries a month.
The GCP project has its own $5 monthly budget; budget alerts and sync failures email only the address in `pipeline/gcp/terraform.tfvars`.

**Querying.**
BigQuery SQL on these tables matches Athena's for everything we use (`count`, `min_by`/`max_by`, window functions); `dt` is a STRING partition column in both.

```bash
bq --project_id=portfolio-manager-lake query --nouse_legacy_sql \
  'SELECT dt, count(*) AS bars FROM pm_lake.bars_1m WHERE dt >= "2026-10-01" GROUP BY dt ORDER BY dt'
```

In the browser: [BigQuery Studio](https://console.cloud.google.com/bigquery?project=portfolio-manager-lake) (dataset `pm_lake` in the explorer) and [the mirror bucket](https://console.cloud.google.com/storage/browser/portfolio-manager-lake-mirror?project=portfolio-manager-lake).

**Checking it is identical.**
`python scripts/check_mirror.py` compares file counts and bytes per table (S3 vs GCS) and runs the same fingerprint SQL on Athena and BigQuery.
Right after an AWS job writes, the two sides differ until the next sync; run one on demand:

```bash
gcloud transfer jobs list --project=portfolio-manager-lake --format='value(name)'
gcloud transfer jobs run <job-name> --project=portfolio-manager-lake --no-async
```

**Changing it.**
The GCP side is Terraform in `pipeline/gcp/` with its state in `gs://portfolio-manager-lake-tfstate`.
Copy `terraform.tfvars.example` to `terraform.tfvars` (not committed), then:

```bash
cd pipeline/gcp
export GOOGLE_OAUTH_ACCESS_TOKEN=$(gcloud auth print-access-token)   # your gcloud login, no key files
terraform init && terraform plan && terraform apply
```

After `terraform init`, `just plan` and `just deploy-gcp` run the plan and apply with the token set for you.
The image tags live in `images.auto.tfvars`, which is committed; `just ml-release` updates the training image's.

BigQuery schemas are generated from `pipeline/pm_pipeline/lake.py`: after changing a Parquet schema, run `python pipeline/gcp/schemas.py` and apply (a test fails if they drift).
A new table needs its prefix added in three places: `MIRRORED_TABLES` in `pipeline/data_stack.py` (the AWS role), `local.tables` in `pipeline/gcp/main.tf`, and `TABLES` in `scripts/check_mirror.py`.

## MLflow (experiment tracking and model registry)

MLflow runs on Cloud Run in the GCP project (`pipeline/gcp/mlflow.tf`, image built from `pipeline/gcp/mlflow/`).

```
you / pipeline jobs --(Google identity)--> Cloud Run "mlflow" (scales to zero, max 2 instances)
                                             |-- runs, metrics, registry --> Postgres (Neon free tier)
you / pipeline jobs --(Google credentials)--> gs://portfolio-manager-lake-mlflow (model files, direct)
```

- **Access:** only Google identities with `roles/run.invoker` (you, as project owner) can reach it; there is no public access. MLflow also rejects any Host header other than its own Cloud Run hostnames and the local proxy.
- **Open the UI:** `just mlflow` (or `just up`, with the dashboard), which runs `gcloud run services proxy mlflow --region=us-central1 --project=portfolio-manager-lake --port=5055`; then http://127.0.0.1:5055. From Python: `mlflow.set_tracking_uri("http://127.0.0.1:5055")` while the proxy runs.
- **Model files** go straight from the client to GCS (`--no-serve-artifacts`), so large checkpoints never pass through Cloud Run's request size limit. Clients therefore need Google credentials that can write the bucket: in this repo, `GOOGLE_APPLICATION_CREDENTIALS` in `.env` points at a personal-account credential file kept separate from any other (e.g. NYU) credentials:
  `CLOUDSDK_CONFIG=$HOME/.config/gcloud-pm gcloud auth application-default login`.
- **Database:** the Postgres connection string exists only in Secret Manager (`mlflow-db-uri`); the server reads the latest version at start. To rotate the password or move to Cloud SQL: `gcloud secrets versions add mlflow-db-uri --data-file=- --project=portfolio-manager-lake`, then redeploy (or wait for the next cold start). Moving data: `pg_dump` / `pg_restore`.
- **Upgrading MLflow:** change the version in `pipeline/gcp/mlflow/Dockerfile`, build with a new tag (`gcloud builds submit pipeline/gcp/mlflow --region=us-central1 --tag=us-central1-docker.pkg.dev/portfolio-manager-lake/containers/mlflow-server:<version>-r1`), set `mlflow_image_tag` in `pipeline/gcp/images.auto.tfvars`, and `just deploy-gcp`.
- **Cost:** $0 when idle (Cloud Run scales to zero; Neon's free plan sleeps after 5 minutes). Expect a few seconds' delay on the first request after idling.
- **Background workers are off:** by default the MLflow 3 server also starts 8 processes for GenAI jobs (LLM judges, online scoring), about 300 MB each.
  They kept the instance near its memory limit and, with Cloud Run's throttled idle CPU, made `runs/search` and the UI's graphql calls hang until the 300 s timeout.
  `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` turns them off; `MLFLOW_DISABLE_TELEMETRY=true` stops usage data leaving the server.
- **What uses it:** the volatility-forecast jobs; see `ml-pipeline.md`.
