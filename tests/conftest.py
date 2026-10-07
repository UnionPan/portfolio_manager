"""Shared test fixtures."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _forget_mlflow_experiment() -> Iterator[None]:
    """mlflow.set_experiment keeps the active experiment in a module global and in
    MLFLOW_EXPERIMENT_ID. Tests that create experiments in a throwaway store would
    otherwise leave the next test pointing at an id its own store does not have
    (its runs and traces then fail to log)."""
    before = os.environ.get("MLFLOW_EXPERIMENT_ID")
    yield
    fluent = sys.modules.get("mlflow.tracking.fluent")
    if fluent is not None:
        fluent._active_experiment_id = None
    if before is None:
        os.environ.pop("MLFLOW_EXPERIMENT_ID", None)
    else:
        os.environ["MLFLOW_EXPERIMENT_ID"] = before
