# MLflow tracking server + model registry for Cloud Run.
#   metadata (runs, params, metrics, registry) -> Postgres (MLFLOW_DB_URI, from Secret Manager)
#   artifacts (models, plots)                  -> GCS, written directly by clients
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
RUN pip install --no-cache-dir \
        "mlflow==3.16.1" \
        "psycopg[binary]>=3.2" \
        "google-cloud-storage>=2.16"

COPY entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh
USER nobody
EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
