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
from typing import Any

from vol_pipeline import settings

log = logging.getLogger("vol_pipeline")

# table -> the version this process read (core.bq.DataVersion), stamped on every run by context_tags()
_DATA_VERSIONS: dict[str, Any] = {}


def record_data(*sources: Any) -> dict[str, Any]:
    """Remember what this job read, from DataFrames (their attrs["data_versions"]) or
    {table: DataVersion} mappings. Every run started afterwards carries tags `data.<table>` (live
    or the history copy read), `data.read_at` and `data.end` (the newest bar), so
    `--data-as-of <data.read_at> --data-end <data.end>` repeats the run on the same data."""
    for src in sources:
        found = src.attrs.get("data_versions", {}) if hasattr(src, "attrs") else src
        _DATA_VERSIONS.update(found or {})
    if _DATA_VERSIONS:
        log.info("data: %s", ", ".join(f"{t}@{v.version}" for t, v in sorted(_DATA_VERSIONS.items())))
    return dict(_DATA_VERSIONS)


def data_versions() -> dict[str, Any]:
    return dict(_DATA_VERSIONS)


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
    tags.update({f"data.{t}": v.version for t, v in _DATA_VERSIONS.items()})
    if reads := [v.read_at for v in _DATA_VERSIONS.values() if v.read_at]:
        tags["data.read_at"] = min(reads)
    if (bars := _DATA_VERSIONS.get("bars_1d")) and bars.last:
        tags["data.end"] = bars.last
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
