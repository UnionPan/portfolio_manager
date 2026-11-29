# MLflow tracking server + model registry on Cloud Run.
#
#   you / pipeline jobs --(Google identity token)--> Cloud Run "mlflow" (scales to zero)
#                                                      |-- metadata --> Postgres (Neon now; Cloud SQL later)
#   you / pipeline jobs --(Google credentials)-----> gs://<project>-mlflow  (model files, direct)
#
# The Postgres connection string lives only in Secret Manager (secret
# "mlflow-db-uri", created by hand so it never touches Terraform state).
# Switching to Cloud SQL later = new secret version + the Cloud SQL connector.
#
# Build the image before applying (Cloud Build, no local Docker), then set mlflow_image_tag in
# images.auto.tfvars:
#   gcloud builds submit pipeline/gcp/mlflow --project=<project> --region=us-central1 \
#     --tag=us-central1-docker.pkg.dev/<project>/containers/mlflow-server:<mlflow-version>-r<n>

variable "mlflow_db_uri_secret_id" {
  description = "Secret Manager secret holding the Postgres connection string (created by hand)."
  type        = string
  default     = "mlflow-db-uri"
}

variable "mlflow_image_tag" {
  description = "Tag of the mlflow-server image: <MLflow version>-r<image revision> (set in images.auto.tfvars)."
  type        = string
}

locals {
  mlflow_image = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}/mlflow-server:${var.mlflow_image_tag}"
}

resource "google_artifact_registry_repository" "containers" {
  location      = var.region
  repository_id = "containers"
  format        = "DOCKER"
  description   = "Container images for the portfolio-manager pipeline"
  labels        = local.labels
}

resource "google_storage_bucket" "mlflow" {
  name                        = "${var.project_id}-mlflow"
  location                    = upper(var.region)
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.labels
}

resource "google_service_account" "mlflow" {
  account_id   = "mlflow-server"
  display_name = "MLflow tracking server"
}

resource "google_storage_bucket_iam_member" "mlflow_artifacts" {
  bucket = google_storage_bucket.mlflow.name
  role   = "roles/storage.objectAdmin" # the UI reads and deletes run artifacts
  member = "serviceAccount:${google_service_account.mlflow.email}"
}

resource "google_secret_manager_secret_iam_member" "mlflow_db_uri" {
  secret_id = "projects/${var.project_id}/secrets/${var.mlflow_db_uri_secret_id}"
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.mlflow.email}"
}

resource "google_cloud_run_v2_service" "mlflow" {
  name                = "mlflow"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false
  labels              = local.labels

  template {
    service_account = google_service_account.mlflow.email
    scaling {
      min_instance_count = 0 # scale to zero: $0 when idle, a few seconds' cold start
      max_instance_count = 2 # protects the database's connection limit
    }
    containers {
      image = local.mlflow_image
      ports {
        container_port = 8080
      }
      resources {
        limits = {
          cpu = "1"
          # ~550 MB in use with GenAI job execution off (it was ~1.9 GB with it on,
          # which is what got 1 GiB instances killed for out-of-memory).
          memory = "2Gi"
        }
        cpu_idle          = true # CPU billed only while serving requests
        startup_cpu_boost = true
      }
      env {
        name  = "MLFLOW_WORKERS"
        value = "1" # uvicorn serves concurrent requests asynchronously in one worker
      }
      env {
        # By default the server also starts 8 background processes (~300 MB each) for
        # GenAI jobs (LLM judges, online scoring), which we don't use. They kept the
        # instance at ~95% of its memory, and on Cloud Run's throttled idle CPU, runs/search
        # and the UI's graphql calls hung until the 300 s request timeout.
        name  = "MLFLOW_SERVER_ENABLE_JOB_EXECUTION"
        value = "false"
      }
      env {
        name  = "MLFLOW_DISABLE_TELEMETRY" # no usage data leaves the server
        value = "true"
      }
      env {
        name  = "GIT_PYTHON_REFRESH" # the image has no git; skip the warning on every lookup
        value = "quiet"
      }
      env {
        name  = "MLFLOW_ARTIFACT_ROOT"
        value = "gs://${google_storage_bucket.mlflow.name}/artifacts"
      }
      env {
        name = "MLFLOW_ALLOWED_HOSTS"
        # both Cloud Run hostnames (mlflow-<project number>.<region>.run.app and the
        # older mlflow-<hash>-<region code>.a.run.app) plus the local proxy
        value = "mlflow-*.run.app,localhost:*,127.0.0.1:*"
      }
      env {
        name = "MLFLOW_DB_URI"
        value_source {
          secret_key_ref {
            secret  = var.mlflow_db_uri_secret_id
            version = "latest"
          }
        }
      }
      startup_probe {
        # first boot creates MLflow's tables in Postgres; allow up to 2 minutes
        http_get {
          path = "/health"
        }
        period_seconds    = 5
        timeout_seconds   = 3
        failure_threshold = 24
      }
    }
  }

  depends_on = [google_secret_manager_secret_iam_member.mlflow_db_uri]
}

# No allUsers binding: only identities with roles/run.invoker can call it
# (you, as project owner; the pipeline's service account later).

output "mlflow_url" {
  value = google_cloud_run_v2_service.mlflow.uri
}

output "mlflow_artifact_root" {
  value = "gs://${google_storage_bucket.mlflow.name}/artifacts"
}
