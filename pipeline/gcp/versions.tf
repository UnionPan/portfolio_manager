terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0"
    }
  }

  # State lives in GCS (versioned), not on a laptop. The bucket was created once with:
  #   gcloud storage buckets create gs://portfolio-manager-lake-tfstate --location=us-central1 \
  #     --uniform-bucket-level-access --public-access-prevention && \
  #   gcloud storage buckets update gs://portfolio-manager-lake-tfstate --versioning
  backend "gcs" {
    bucket = "portfolio-manager-lake-tfstate"
    prefix = "mirror"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
  # Bill API quota (Storage Transfer, Billing Budgets) to this project when
  # running with user credentials.
  user_project_override = true
  billing_project       = var.project_id
}
