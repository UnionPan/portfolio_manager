# The ML jobs: volatility forecasts and the portfolio engine's risk checks (code: pipeline/vol_pipeline).
#
#   Cloud Scheduler --(ml-scheduler identity)--> Cloud Run job "vol-train"      Sat 10:00 ET
#                                            --> Cloud Run job "vol-forecast"   Tue-Sat 09:00 ET
#                                            --> Cloud Run job "vol-evaluate"   Tue-Sat 09:30 ET
#                                            --> Cloud Run job "risk-evaluate"  Tue-Sat 10:00 ET
#                                            --> Cloud Run job "risk-backtest"  Sat 12:00 ET
#                                            --> Cloud Run job "decision-backtest"  Sat 13:00 ET
#   every job runs as ml-pipeline:
#     read   BigQuery pm_lake (over gs://<project>-mirror)
#     track  MLflow (Cloud Run "mlflow", Google ID token) + model files in gs://<project>-mlflow
#     write  gs://<project>-ml/forecasts/dt=<session>/       ->  BigQuery pm_ml.forecasts
#            gs://<project>-ml/scores/dt=<session>/          ->  BigQuery pm_ml.forecast_scores
#            gs://<project>-ml/risk_scores/dt=<session>/     ->  BigQuery pm_ml.risk_scores
#
# 09:00 ET is after the mirror sync (12:30 UTC = 08:30 EDT / 07:30 EST). Saturday's
# training runs after Saturday's forecast, so a new champion first forecasts on Tuesday.
#
# Build the image before applying (Cloud Build, no local Docker):
#   gcloud builds submit . --config=pipeline/vol_pipeline/cloudbuild.yaml --region=us-central1 \
#     --project=<project> --substitutions=_TAG=$(git rev-parse --short HEAD)

variable "vol_pipeline_image_tag" {
  description = "Tag of the vol-pipeline image: the short git commit it was built from."
  type        = string
  default     = "6fbd16e"
}

locals {
  vol_image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}/vol-pipeline:${var.vol_pipeline_image_tag}"

  vol_jobs = {
    vol-train = {
      module   = "vol_pipeline.train"
      args     = []
      cpu      = "2"
      memory   = "4Gi"   # ~1 GB peak on a laptop for 180 symbols x 10 years
      timeout  = "3600s" # five horizons, ~8 minutes each
      schedule = "0 10 * * 6"
      about    = "Weekly, per horizon: walk-forward comparison, register the best HAR, promote it if it beats EWMA"
    }
    vol-forecast = {
      module   = "vol_pipeline.forecast"
      args     = []
      cpu      = "1"
      memory   = "1Gi"
      timeout  = "600s"
      schedule = "0 9 * * 2-6"
      about    = "Daily: variance over every holding horizon for every symbol from each horizon's @champion"
    }
    vol-evaluate = {
      module   = "vol_pipeline.evaluate"
      args     = []
      cpu      = "1"
      memory   = "1Gi"
      timeout  = "600s"
      schedule = "30 9 * * 2-6"
      about    = "Daily: score published forecasts whose window has passed; alert if a champion falls behind EWMA"
    }
    risk-evaluate = {
      module   = "vol_pipeline.risk"
      args     = ["score"]
      cpu      = "2"
      memory   = "4Gi"
      timeout  = "3600s" # the first run backfills from 2025; later runs take minutes
      schedule = "0 10 * * 2-6"
      about    = "Daily: score the engine's reported risk on reference books; alert if it is miscalibrated"
    }
    risk-backtest = {
      module   = "vol_pipeline.risk"
      args     = ["backtest"]
      cpu      = "2"
      memory   = "4Gi"
      timeout  = "3600s"
      schedule = "0 12 * * 6"
      about    = "Weekly: walk-forward comparison of risk models (vol x correlation) at every horizon, in MLflow"
    }
    decision-backtest = {
      module   = "vol_pipeline.decisions"
      args     = []
      cpu      = "2"
      memory   = "4Gi"
      timeout  = "3600s"
      schedule = "0 13 * * 6"
      about    = "Weekly: what each return model earns net of costs against simple baselines, in MLflow"
    }
  }
}

resource "google_project_service" "scheduler" {
  service            = "cloudscheduler.googleapis.com"
  disable_on_destroy = false
}

# ---- Output: forecasts in GCS, queryable in BigQuery ------------------- #

resource "google_storage_bucket" "ml" {
  name                        = "${var.project_id}-ml"
  location                    = upper(var.region)
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.labels

  # a re-run overwrites its day's file: the replaced one stays readable for a year
  versioning {
    enabled = true
  }
  lifecycle_rule {
    condition {
      days_since_noncurrent_time = 365
    }
    action {
      type = "Delete"
    }
  }
}

resource "google_bigquery_dataset" "ml" {
  dataset_id                 = "pm_ml"
  location                   = var.region
  description                = "Outputs of the ML pipeline (pipeline/vol_pipeline)"
  delete_contents_on_destroy = true
  labels                     = local.labels
}

resource "google_bigquery_table" "forecasts" {
  dataset_id          = google_bigquery_dataset.ml.dataset_id
  table_id            = "forecasts"
  description         = "Daily volatility forecasts: one row per symbol and session (dt), with the model version that made them"
  deletion_protection = false
  labels              = local.labels

  external_data_configuration {
    source_format = "PARQUET"
    autodetect    = false
    # generated from vol_pipeline/settings.py by pipeline/gcp/schemas.py
    schema      = file("${path.module}/schemas/forecasts.json")
    source_uris = ["gs://${google_storage_bucket.ml.name}/forecasts/*"]
    hive_partitioning_options {
      mode                     = "CUSTOM"
      source_uri_prefix        = "gs://${google_storage_bucket.ml.name}/forecasts/{dt:STRING}"
      require_partition_filter = false
    }
  }
}

resource "google_bigquery_table" "backtest" {
  dataset_id          = google_bigquery_dataset.ml.dataset_id
  table_id            = "backtest"
  description         = "Walk-forward forecasts of every candidate model from the latest training run, with what was realized"
  deletion_protection = false
  labels              = local.labels

  external_data_configuration {
    source_format = "PARQUET"
    autodetect    = false
    # generated from vol_pipeline/settings.py by pipeline/gcp/schemas.py
    schema      = file("${path.module}/schemas/backtest.json")
    source_uris = ["gs://${google_storage_bucket.ml.name}/backtest/*.parquet"]
  }
}

resource "google_bigquery_table" "forecast_scores" {
  dataset_id          = google_bigquery_dataset.ml.dataset_id
  table_id            = "forecast_scores"
  description         = "Published forecasts graded once their 3 sessions passed: realized variance and QLIKE per symbol, session and variant"
  deletion_protection = false
  labels              = local.labels

  external_data_configuration {
    source_format = "PARQUET"
    autodetect    = false
    # generated from vol_pipeline/settings.py by pipeline/gcp/schemas.py
    schema      = file("${path.module}/schemas/forecast_scores.json")
    source_uris = ["gs://${google_storage_bucket.ml.name}/scores/*"]
    hive_partitioning_options {
      mode                     = "CUSTOM"
      source_uri_prefix        = "gs://${google_storage_bucket.ml.name}/scores/{dt:STRING}"
      require_partition_filter = false
    }
  }
}

resource "google_bigquery_table" "risk_scores" {
  dataset_id          = google_bigquery_dataset.ml.dataset_id
  table_id            = "risk_scores"
  description         = "The portfolio engine's reported risk graded once each holding window passed: predicted, flat-correlation check, reported and realized per decision session, horizon and reference book"
  deletion_protection = false
  labels              = local.labels

  external_data_configuration {
    source_format = "PARQUET"
    autodetect    = false
    # generated from vol_pipeline/settings.py by pipeline/gcp/schemas.py
    schema      = file("${path.module}/schemas/risk_scores.json")
    source_uris = ["gs://${google_storage_bucket.ml.name}/risk_scores/*"]
    hive_partitioning_options {
      mode                     = "CUSTOM"
      source_uri_prefix        = "gs://${google_storage_bucket.ml.name}/risk_scores/{dt:STRING}"
      require_partition_filter = false
    }
  }
}

# ---- Identity of the jobs: exactly what they touch --------------------- #

resource "google_service_account" "ml_pipeline" {
  account_id   = "ml-pipeline"
  display_name = "Vol-forecast jobs (vol-train, vol-forecast)"
}

resource "google_project_iam_member" "ml_pipeline" {
  for_each = toset(["roles/bigquery.jobUser", "roles/bigquery.readSessionUser"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.ml_pipeline.email}"
}

resource "google_bigquery_dataset_iam_member" "ml_reads_lake" {
  dataset_id = google_bigquery_dataset.lake.dataset_id
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.ml_pipeline.email}"
}

resource "google_bigquery_dataset_iam_member" "ml_reads_ml" {
  dataset_id = google_bigquery_dataset.ml.dataset_id # vol-evaluate reads the published forecasts
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.ml_pipeline.email}"
}

resource "google_storage_bucket_iam_member" "ml_reads_mirror" {
  bucket = google_storage_bucket.mirror.name # the external tables' files
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.ml_pipeline.email}"
}

resource "google_storage_bucket_iam_member" "ml_writes" {
  for_each = toset([google_storage_bucket.ml.name, google_storage_bucket.mlflow.name])
  bucket   = each.value
  role     = "roles/storage.objectAdmin" # forecasts overwrite a session's file; MLflow artifacts
  member   = "serviceAccount:${google_service_account.ml_pipeline.email}"
}

resource "google_cloud_run_v2_service_iam_member" "ml_calls_mlflow" {
  name     = google_cloud_run_v2_service.mlflow.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.ml_pipeline.email}"
}

# ---- The jobs ---------------------------------------------------------- #

resource "google_cloud_run_v2_job" "vol" {
  for_each            = local.vol_jobs
  name                = each.key
  location            = var.region
  deletion_protection = false
  labels              = local.labels

  template {
    labels = local.labels
    template {
      service_account = google_service_account.ml_pipeline.email
      timeout         = each.value.timeout
      max_retries     = 1 # one more try for transient errors (e.g. MLflow cold start)
      containers {
        image = local.vol_image
        args  = concat([each.value.module], each.value.args)
        resources {
          limits = {
            cpu    = each.value.cpu
            memory = each.value.memory
          }
        }
        env {
          name  = "MLFLOW_TRACKING_URI"
          value = google_cloud_run_v2_service.mlflow.uri
        }
        env {
          name  = "GOOGLE_CLOUD_PROJECT"
          value = var.project_id
        }
      }
    }
  }

  depends_on = [
    google_project_iam_member.ml_pipeline,
    google_bigquery_dataset_iam_member.ml_reads_lake,
    google_bigquery_dataset_iam_member.ml_reads_ml,
    google_storage_bucket_iam_member.ml_reads_mirror,
    google_storage_bucket_iam_member.ml_writes,
    google_cloud_run_v2_service_iam_member.ml_calls_mlflow,
  ]
}

# ---- Schedules --------------------------------------------------------- #

resource "google_service_account" "ml_scheduler" {
  account_id   = "ml-scheduler"
  display_name = "Cloud Scheduler: starts the ML jobs"
}

resource "google_cloud_run_v2_job_iam_member" "scheduler_runs_job" {
  for_each = google_cloud_run_v2_job.vol
  name     = each.value.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.ml_scheduler.email}"
}

resource "google_cloud_scheduler_job" "vol" {
  for_each    = local.vol_jobs
  name        = each.key
  region      = var.region
  description = each.value.about
  schedule    = each.value.schedule
  time_zone   = "America/New_York"

  retry_config {
    retry_count = 0 # the Cloud Run job retries itself; this only starts it
  }

  http_target {
    http_method = "POST"
    uri         = "https://run.googleapis.com/v2/projects/${var.project_id}/locations/${var.region}/jobs/${each.key}:run"
    oauth_token {
      service_account_email = google_service_account.ml_scheduler.email
      scope                 = "https://www.googleapis.com/auth/cloud-platform"
    }
  }

  depends_on = [google_project_service.scheduler, google_cloud_run_v2_job_iam_member.scheduler_runs_job]
}

# ---- Alert: a job execution failed (same single email channel) --------- #

resource "google_monitoring_alert_policy" "vol_job_failed" {
  project      = var.project_id
  display_name = "vol pipeline: a Cloud Run job execution failed"
  combiner     = "OR"
  documentation {
    content   = "An ML job execution (vol-train, vol-forecast, vol-evaluate, risk-evaluate, risk-backtest or decision-backtest) failed after its retry. Console: Cloud Run -> Jobs -> the job -> Executions -> Logs. MLflow keeps the run (status FAILED) with its parameters."
    mime_type = "text/markdown"
  }
  conditions {
    display_name = "failed executions"
    condition_threshold {
      filter          = "resource.type = \"cloud_run_job\" AND metric.type = \"run.googleapis.com/job/completed_execution_count\" AND metric.labels.result = \"failed\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "0s"
      aggregations {
        alignment_period   = "300s"
        per_series_aligner = "ALIGN_SUM"
      }
    }
  }
  alert_strategy {
    auto_close = "86400s"
  }
  notification_channels = [google_monitoring_notification_channel.email.id]
}

resource "google_monitoring_alert_policy" "vol_champion_degraded" {
  project      = var.project_id
  display_name = "vol pipeline: champion worse than EWMA on live forecasts"
  combiner     = "OR"
  documentation {
    content   = "vol-evaluate found the champion significantly worse than the EWMA baseline over the last 20 scored sessions (Diebold-Mariano, p < 0.10). Nothing was rolled back. Check the Volatility tab and MLflow experiment vol-forecast-live; to roll back, move the alias: mlflow.MlflowClient().set_registered_model_alias(\"vol-har\", \"champion\", \"<version>\")."
    mime_type = "text/markdown"
  }
  conditions {
    display_name = "vol_champion_degraded logged"
    condition_matched_log {
      filter = "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"vol-evaluate\" AND jsonPayload.event=\"vol_champion_degraded\""
    }
  }
  alert_strategy {
    notification_rate_limit {
      period = "86400s" # at most one email a day
    }
    auto_close = "604800s"
  }
  notification_channels = [google_monitoring_notification_channel.email.id]
}

resource "google_monitoring_alert_policy" "risk_model_miscalibrated" {
  project      = var.project_id
  display_name = "portfolio engine: reported risk miscalibrated on live books"
  combiner     = "OR"
  documentation {
    content   = "risk-evaluate found the engine's reported risk off for discretionary-style reference books over the last 126 scored sessions: the whole 90% interval of realized / reported variance lies above 1.5 (understated) or below 0.67 (overstated). Nothing changed on its own. Check MLflow experiment risk-model-live (calibration.csv) and pm_ml.risk_scores; docs/portfolio-engine.md section 9 explains the checks."
    mime_type = "text/markdown"
  }
  conditions {
    display_name = "risk_model_miscalibrated logged"
    condition_matched_log {
      filter = "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"risk-evaluate\" AND jsonPayload.event=\"risk_model_miscalibrated\""
    }
  }
  alert_strategy {
    notification_rate_limit {
      period = "86400s" # at most one email a day
    }
    auto_close = "604800s"
  }
  notification_channels = [google_monitoring_notification_channel.email.id]
}

output "risk_scores_table" {
  value = "${var.project_id}.${google_bigquery_dataset.ml.dataset_id}.${google_bigquery_table.risk_scores.table_id}"
}

output "scores_table" {
  value = "${var.project_id}.${google_bigquery_dataset.ml.dataset_id}.${google_bigquery_table.forecast_scores.table_id}"
}

output "ml_bucket" {
  value = google_storage_bucket.ml.name
}

output "backtest_table" {
  value = "${var.project_id}.${google_bigquery_dataset.ml.dataset_id}.${google_bigquery_table.backtest.table_id}"
}

output "forecasts_table" {
  value = "${var.project_id}.${google_bigquery_dataset.ml.dataset_id}.${google_bigquery_table.forecasts.table_id}"
}
