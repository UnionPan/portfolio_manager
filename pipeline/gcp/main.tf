# GCP mirror of the AWS market-data lake.
#
#   S3 (AWS, source of truth) --Storage Transfer, daily 12:30 UTC--> GCS bucket
#                                                                    |
#                                     BigQuery dataset pm_lake: external tables
#                                     over the same Parquet files (same SQL as Athena)
#
# 12:30 UTC is 08:30 EDT / 07:30 EST: after the AWS jobs that finish the previous
# session (end_of_day 16:30, macro 18:00, daily_history 07:00 ET).

locals {
  labels = { project = "portfolio-manager" }

  tables = {
    bars_1m         = { partitioned = true, description = "1-minute bars, regular session, raw prices; dt = US/Eastern trading date" }
    quotes          = { partitioned = true, description = "Bid/ask/last snapshots every 5 minutes in market hours" }
    earnings        = { partitioned = true, description = "Earnings dates and EPS as known on each snapshot date (dt)" }
    bars_1d         = { partitioned = false, description = "Official daily bars since 2016: closing-auction close, consolidated volume, split-adjusted" }
    macro_daily     = { partitioned = false, description = "FRED observations with every vintage (realtime_start/realtime_end)" }
    universe        = { partitioned = false, description = "The collection universe (latest snapshot)" }
    dividends       = { partitioned = false, description = "Cash dividends since 2016: ex-date and amount on today's share basis (Yahoo Finance)" }
    analyst_ratings = { partitioned = true, description = "Analyst ratings and price targets as shown on each snapshot date (dt)" }
    fundamentals    = { partitioned = false, description = "Every XBRL fact in SEC filings, one row per fact and filing; point-in-time by filed" }
    insider_trades  = { partitioned = false, description = "SEC Form 4 non-derivative transactions since 2016; point-in-time by filing_date" }
    short_interest  = { partitioned = false, description = "FINRA short interest per settlement date (published about a week later)" }
  }

  # tables rewritten in place: a rewrite that changes past rows keeps the table it replaced under
  # history/<table>/replaced=<UTC time>/ (pm_pipeline.lake.HISTORY_TABLES), queryable as pm_lake.<table>_history
  versioned = ["bars_1d", "universe", "dividends", "short_interest"]

  start = [for p in split("-", var.sync_start_date) : tonumber(p)]
}

data "google_project" "this" {
  project_id = var.project_id
}

# The Google-managed identity Storage Transfer runs as. AWS trusts its subject ID.
data "google_storage_transfer_project_service_account" "sts" {
  project = var.project_id
}

# ---- Storage ---------------------------------------------------------- #

resource "google_storage_bucket" "mirror" {
  name                        = "${var.project_id}-mirror"
  location                    = upper(var.region)
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true # a copy: S3 is the source of truth
  labels                      = local.labels
}

resource "google_storage_bucket_iam_member" "sts_writes_mirror" {
  bucket = google_storage_bucket.mirror.name
  role   = "roles/storage.admin"
  member = "serviceAccount:${data.google_storage_transfer_project_service_account.sts.email}"
}

resource "google_storage_transfer_job" "s3_mirror" {
  count       = var.aws_role_arn == "" ? 0 : 1
  project     = var.project_id
  description = "Daily mirror of the AWS market-data lake (S3) into GCS"

  transfer_spec {
    aws_s3_data_source {
      bucket_name = var.aws_bucket
      role_arn    = var.aws_role_arn
    }
    gcs_data_sink {
      bucket_name = google_storage_bucket.mirror.name
    }
    object_conditions {
      include_prefixes = concat([for t in keys(local.tables) : "${t}/"], ["history/", "account/"])
    }
    transfer_options {
      overwrite_when = "DIFFERENT"
      # an exact mirror: files deleted in S3 (merged quote snapshots) go here too
      delete_objects_unique_in_sink = true
    }
  }

  schedule {
    schedule_start_date {
      year  = local.start[0]
      month = local.start[1]
      day   = local.start[2]
    }
    start_time_of_day {
      hours   = 12
      minutes = 30
      seconds = 0
      nanos   = 0
    }
  }

  logging_config {
    log_actions       = ["FIND", "COPY", "DELETE"]
    log_action_states = ["FAILED"]
  }

  depends_on = [google_storage_bucket_iam_member.sts_writes_mirror]
}

# ---- BigQuery: the same tables, over the mirrored Parquet -------------- #

resource "google_bigquery_dataset" "lake" {
  dataset_id                 = "pm_lake"
  location                   = var.region
  description                = "Mirror of the AWS pm_lake (Athena) tables, as external tables over GCS"
  delete_contents_on_destroy = true
  labels                     = local.labels
}

resource "google_bigquery_table" "lake" {
  for_each            = local.tables
  dataset_id          = google_bigquery_dataset.lake.dataset_id
  table_id            = each.key
  description         = each.value.description
  deletion_protection = false
  labels              = local.labels

  external_data_configuration {
    source_format = "PARQUET"
    autodetect    = false
    # generated from pipeline/pm_pipeline/lake.py by pipeline/gcp/schemas.py
    schema      = file("${path.module}/schemas/${each.key}.json")
    source_uris = ["gs://${google_storage_bucket.mirror.name}/${each.key}/*"]

    dynamic "hive_partitioning_options" {
      for_each = each.value.partitioned ? [1] : []
      content {
        mode                     = "CUSTOM"
        source_uri_prefix        = "gs://${google_storage_bucket.mirror.name}/${each.key}/{dt:STRING}"
        require_partition_filter = false
      }
    }
  }
}

# The tables as they were before a rewrite changed past rows: read one with WHERE replaced = '...'
# (core.bq readers with as_of= pick the copy that was live then, else the live table).
resource "google_bigquery_table" "history" {
  for_each            = toset(local.versioned)
  dataset_id          = google_bigquery_dataset.lake.dataset_id
  table_id            = "${each.key}_history"
  description         = "${each.key} as it was before each rewrite that changed past rows (replaced = UTC time of that rewrite)"
  deletion_protection = false
  labels              = local.labels

  external_data_configuration {
    source_format = "PARQUET"
    autodetect    = false
    schema        = file("${path.module}/schemas/${each.key}.json")
    source_uris   = ["gs://${google_storage_bucket.mirror.name}/history/${each.key}/*"]

    hive_partitioning_options {
      mode                     = "CUSTOM"
      source_uri_prefix        = "gs://${google_storage_bucket.mirror.name}/history/${each.key}/{replaced:STRING}"
      require_partition_filter = true # never scan every copy by accident
    }
  }
}

# ---- Alerts: one email address, nothing else --------------------------- #

resource "google_monitoring_notification_channel" "email" {
  project      = var.project_id
  display_name = "Portfolio manager alerts"
  type         = "email"
  labels       = { email_address = var.alert_email }
}

resource "google_monitoring_alert_policy" "sync_failed" {
  project      = var.project_id
  display_name = "pm-lake mirror: S3 -> GCS sync failed"
  combiner     = "OR"
  documentation {
    content   = "A Storage Transfer action from the AWS lake failed. See the transfer job's operations in the console (Storage Transfer) and its logs."
    mime_type = "text/markdown"
  }
  conditions {
    display_name = "Storage Transfer logged a failed action"
    condition_matched_log {
      filter = "resource.type=\"storage_transfer_job\" AND severity>=ERROR"
    }
  }
  alert_strategy {
    notification_rate_limit {
      period = "3600s"
    }
    auto_close = "86400s"
  }
  notification_channels = [google_monitoring_notification_channel.email.id]
}

resource "google_billing_budget" "project" {
  billing_account = var.billing_account
  display_name    = "portfolio-manager-lake"

  budget_filter {
    projects = ["projects/${data.google_project.this.number}"]
  }
  amount {
    specified_amount {
      currency_code = "USD"
      units         = tostring(var.monthly_budget_usd)
    }
  }
  threshold_rules {
    threshold_percent = 0.5
  }
  threshold_rules {
    threshold_percent = 1.0
  }
  threshold_rules {
    threshold_percent = 1.0
    spend_basis       = "FORECASTED_SPEND"
  }
  all_updates_rule {
    monitoring_notification_channels = [google_monitoring_notification_channel.email.id]
    disable_default_iam_recipients   = true
  }
}
