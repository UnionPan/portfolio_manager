output "mirror_bucket" {
  value = google_storage_bucket.mirror.name
}

output "bigquery_dataset" {
  value = "${var.project_id}.${google_bigquery_dataset.lake.dataset_id}"
}

output "transfer_service_account" {
  value = data.google_storage_transfer_project_service_account.sts.email
}

output "transfer_subject_id" {
  description = "Put this in pipeline/cdk.json (gcp_transfer_subject_id) so AWS trusts the transfer."
  value       = data.google_storage_transfer_project_service_account.sts.subject_id
}

output "transfer_job" {
  value = try(google_storage_transfer_job.s3_mirror[0].name, "(set aws_role_arn to create it)")
}
