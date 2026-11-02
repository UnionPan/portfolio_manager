variable "project_id" {
  description = "GCP project that holds the mirror."
  type        = string
}

variable "region" {
  description = "Region for the bucket and BigQuery dataset (must match for external tables)."
  type        = string
  default     = "us-central1"
}

variable "billing_account" {
  description = "Billing account ID for the budget, e.g. 000000-000000-000000."
  type        = string
}

variable "alert_email" {
  description = "The only address that receives this project's alerts (budget, mirror sync, job failures)."
  type        = string
}

variable "monthly_budget_usd" {
  description = "Monthly budget for this project."
  type        = number
  default     = 5
}

variable "aws_bucket" {
  description = "Source S3 bucket (the AWS data lake)."
  type        = string
}

variable "aws_role_arn" {
  description = <<-EOT
    IAM role in the AWS account that the Storage Transfer Service assumes with its
    Google identity (no AWS keys stored). Created by the CDK stack once
    gcp_transfer_subject_id is set in pipeline/cdk.json. Leave empty on the
    first apply; the transfer job is created once it is set.
  EOT
  type        = string
  default     = ""
}

variable "sync_start_date" {
  description = "First day the daily sync runs (YYYY-MM-DD)."
  type        = string
}
