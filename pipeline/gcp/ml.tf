# The training job: the vol-har model, one for every horizon (code: pipeline/vol_pipeline/train.py).
#
#   Cloud Scheduler --(ml-scheduler identity)--> Cloud Run job "vol-train"   Sat 10:00 ET
#   it runs as ml-pipeline:
#     read   BigQuery pm_lake (over gs://<project>-mirror)
#     track  MLflow (Cloud Run "mlflow", Google ID token) + model files in gs://<project>-mlflow
#     register a version of vol-har, move @champion if it wins, and keep the
#     walk-forward backtest of every horizon with the run (artifact backtest/predictions.parquet)
#
# Forecasts are not published: the dashboard serves @champion itself (app/backend/serving.py).
#
# Build the image before applying (Cloud Build, no local Docker):
#   gcloud builds submit . --config=pipeline/vol_pipeline/cloudbuild.yaml --region=us-central1 \
#     --project=<project> --substitutions=_TAG=$(git rev-parse --short HEAD)

variable "vol_pipeline_image_tag" {
  description = "Tag of the vol-pipeline image: the short git commit it was built from."
  type        = string
  default     = "4b540bc"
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
  }
}

resource "google_project_service" "scheduler" {
  service            = "cloudscheduler.googleapis.com"
  disable_on_destroy = false
}

# ---- Identity of the jobs: exactly what they touch --------------------- #

resource "google_service_account" "ml_pipeline" {
  account_id   = "ml-pipeline"
  display_name = "Vol model training (vol-train)"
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

resource "google_storage_bucket_iam_member" "ml_reads_mirror" {
  bucket = google_storage_bucket.mirror.name # the external tables' files
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.ml_pipeline.email}"
}

resource "google_storage_bucket_iam_member" "ml_writes" {
  for_each = toset([google_storage_bucket.mlflow.name])
  bucket   = each.value
  role     = "roles/storage.objectAdmin" # MLflow artifacts: models, plots, the backtest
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
    content   = "The vol-train execution failed after its retry. Console: Cloud Run -> Jobs -> vol-train -> Executions -> Logs. MLflow keeps the run (status FAILED) with its parameters."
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
