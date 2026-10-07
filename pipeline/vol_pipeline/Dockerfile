# The ML jobs (Cloud Run jobs vol-train, vol-forecast, vol-evaluate, risk-evaluate and
# risk-backtest; see pipeline/gcp/ml.tf). Build context is the repo root, so the image gets
# the shared core modules and the portfolio engine; .gcloudignore at the root uploads only
# what this needs. Build with Cloud Build (no local Docker):
#   gcloud builds submit . --config=pipeline/vol_pipeline/cloudbuild.yaml --region=us-central1 \
#     --project=portfolio-manager-lake --substitutions=_TAG=$(git rev-parse --short HEAD)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp \
    PYTHONPATH=/app MLFLOW_DISABLE_AGENT_HINT=1 GIT_PYTHON_REFRESH=quiet
WORKDIR /app

COPY pipeline/vol_pipeline/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY core/__init__.py core/conventions.py core/volmodels.py core/voleval.py core/bq.py \
     core/covariance.py core/costs.py core/black_litterman.py core/
COPY core/engine/*.py core/engine/
COPY pipeline/vol_pipeline/*.py vol_pipeline/

# Recorded on every MLflow run (tag mlflow.source.git.commit)
ARG GIT_COMMIT=unknown
ENV GIT_COMMIT=$GIT_COMMIT

USER nobody
ENTRYPOINT ["python", "-m"]
CMD ["vol_pipeline.forecast"]
