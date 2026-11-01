"""Optional MLflow tracing for the agents.

Off by default, so tests, notebooks and the eval runner never write traces (an
unconfigured MLflow drops an `mlflow.db` and `mlruns/` into the working
directory). An entry point turns it on with `setup()`; from then on each agent
run is one trace: an AGENT span for the run, a TOOL span per tool call, and the
LLM calls (from MLflow's LiteLLM autolog) nested inside.

Server: MLFLOW_TRACKING_URI, else the laptop proxy to the Cloud Run tracking
server (`gcloud run services proxy mlflow --port=5055`, as in
pipeline/vol_pipeline). If it is unreachable, tracing stays off and the app runs
exactly as before.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import requests
from loguru import logger

LOCAL_TRACKING_URI = "http://127.0.0.1:5055/"
EXPERIMENT = "portfolio-agents"

_enabled = False


class _NoSpan:
    """Stands in for an MLflow span while tracing is off."""

    def set_outputs(self, outputs: Any) -> None: ...
    def set_attribute(self, key: str, value: Any) -> None: ...
    def set_status(self, status: str) -> None: ...


def setup() -> bool:
    """Send agent traces to the MLflow tracking server. Returns whether tracing is on."""
    global _enabled
    uri = os.environ.get("MLFLOW_TRACKING_URI", LOCAL_TRACKING_URI)
    try:
        requests.get(uri.rstrip("/") + "/health", timeout=3).raise_for_status()
    except requests.RequestException as exc:
        logger.warning(
            f"MLflow not reachable at {uri} ({type(exc).__name__}); agent tracing is off"
        )
        return False

    import mlflow

    mlflow.set_tracking_uri(uri)
    try:
        mlflow.set_experiment(EXPERIMENT)
        # Only LiteLLM: a blanket mlflow.autolog() would also autolog sklearn and
        # open a run for every Ledoit-Wolf fit behind the frontier endpoint.
        mlflow.litellm.autolog()
    except Exception as exc:  # e.g. the experiment was deleted in the UI: the app must still start
        logger.warning(f"MLflow at {uri} refused experiment {EXPERIMENT!r} ({exc}); agent tracing is off. "
                       "Restore it in the MLflow UI (or delete it permanently) to turn tracing back on.")
        return False
    _enabled = True
    logger.info(f"Agent traces -> {uri} (experiment {EXPERIMENT!r})")
    return True


@contextmanager
def span(name: str, span_type: str, inputs: dict[str, Any]) -> Iterator[Any]:
    """An MLflow span (`span_type` is an mlflow SpanType such as "AGENT") once
    `setup()` has run; otherwise a no-op stand-in with the same setters."""
    if not _enabled:
        yield _NoSpan()
        return
    import mlflow

    with mlflow.start_span(name=name, span_type=span_type) as s:
        s.set_inputs(inputs)
        yield s
