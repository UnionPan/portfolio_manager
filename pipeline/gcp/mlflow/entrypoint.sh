#!/bin/sh
# Start the MLflow server. Configuration comes from Cloud Run (see ../mlflow.tf).
set -eu

# The secret may carry a trailing newline from how it was entered.
DB_URI=$(printf '%s' "$MLFLOW_DB_URI" | tr -d '\r\n')

# --no-serve-artifacts: clients read/write model files in GCS themselves, so
# multi-GB checkpoints never pass through Cloud Run's 32 MB request limit.
exec mlflow server \
  --backend-store-uri "$DB_URI" \
  --default-artifact-root "$MLFLOW_ARTIFACT_ROOT" \
  --no-serve-artifacts \
  --host 0.0.0.0 \
  --port "${PORT:-8080}" \
  --workers "${MLFLOW_WORKERS:-2}" \
  --allowed-hosts "$MLFLOW_ALLOWED_HOSTS"
