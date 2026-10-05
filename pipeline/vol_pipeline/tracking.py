"""Connect to the MLflow tracking server.

On a laptop: through `gcloud run services proxy mlflow --port=5055`, which
attaches your Google identity, so the client needs no token.

On Cloud Run: MLFLOW_TRACKING_URI is the service's https URL. The job's
service account mints a Google ID token for that URL from the metadata
server; MLflow sends it as `Authorization: Bearer ...`. Tokens last an hour,
longer than either job runs.
"""

from __future__ import annotations

import logging
import os
import sys

from vol_pipeline import settings

log = logging.getLogger("vol_pipeline")


def setup_logging() -> None:
    # stdout for the pipeline's own lines; MLflow's warnings stay on stderr
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def load_dotenv() -> None:
    """Laptop only: GOOGLE_APPLICATION_CREDENTIALS etc. from the repo's .env."""
    try:
        from dotenv import load_dotenv as _load
    except ImportError:  # not installed in the job image, which needs no .env
        return
    from pathlib import Path

    _load(Path(__file__).resolve().parents[2] / ".env")


def context_tags() -> dict[str, str]:
    """Where a run came from: laptop or Cloud Run (with the execution to find its logs)."""
    tags = {"runner": "cloud-run" if os.environ.get("CLOUD_RUN_JOB") else "laptop"}
    if execution := os.environ.get("CLOUD_RUN_EXECUTION"):
        tags["cloud_run_execution"] = execution
    if commit := os.environ.get("GIT_COMMIT"):  # baked into the job image at build time
        tags["mlflow.source.git.commit"] = commit
    return tags


def connect() -> str:
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", settings.LOCAL_TRACKING_URI)
    if uri.startswith("https://") and not os.environ.get("MLFLOW_TRACKING_TOKEN"):
        import google.auth.transport.requests
        import google.oauth2.id_token

        os.environ["MLFLOW_TRACKING_TOKEN"] = google.oauth2.id_token.fetch_id_token(
            google.auth.transport.requests.Request(), uri)
    mlflow.set_tracking_uri(uri)
    log.info("MLflow tracking server: %s", uri)
    return uri
