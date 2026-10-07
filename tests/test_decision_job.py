"""The weekly decision-backtest job (vol_pipeline.decisions) against a throwaway MLflow (SQLite)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_engine_decisions import _market  # noqa: E402
from vol_pipeline import decisions, settings  # noqa: E402

from core.engine import Engine  # noqa: E402


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> mlflow.MlflowClient:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    for var in ("CLOUD_RUN_JOB", "CLOUD_RUN_EXECUTION", "GIT_COMMIT"):
        monkeypatch.delenv(var, raising=False)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    yield mlflow.MlflowClient()
    mlflow.set_tracking_uri(None)


def test_logs_every_policy_and_the_comparisons(tracking: mlflow.MlflowClient) -> None:
    eng = Engine(_market(n_days=700, n=24))
    results = decisions.run(eng, horizons=[10], start="2022-06-01", top_n=None)
    assert set(results[10]) == set(decisions.dec.default_grid(10))
    runs = mlflow.search_runs(experiment_names=[settings.DECISION_EXPERIMENT])
    parent = runs[runs["tags.mlflow.parentRunId"].isna()].iloc[0]
    children = runs[runs["tags.mlflow.parentRunId"] == parent["run_id"]]
    assert len(children) == len(results[10]) and children["metrics.ann_return"].notna().all()
    # a return model with no track record yet (IC 0) keeps a long/short book in cash: no Sharpe ratio
    cash = [n for n, r in results[10].items() if (r.rows["gross"] < 1e-6).all()]
    assert children["metrics.sharpe"].isna().sum() == len(cash)
    assert "tags.evidence" in parent and pd.notna(parent["tags.evidence"])
    table = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=parent["run_id"], artifact_path="comparisons.csv"))
    assert len(table) == len(decisions.COMPARISONS)
    assert (table["p_a_better"].between(0, 1) | table["p_a_better"].isna()).all()
    nav = mlflow.artifacts.download_artifacts(run_id=children["run_id"].iloc[0], artifact_path="nav.csv")
    assert len(pd.read_csv(nav)) == len(next(iter(results[10].values())).rows)
