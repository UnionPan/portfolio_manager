"""Post-run diagnostics. Run: python -m core.model_research.analysis RUN_DIRECTORY."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from core.model_research.data import daily_panel, macro_asof
from core.model_research.study import common_predictions, score_predictions


def moving_block_interval(values, block=5, draws=2000):
    """Circular moving-block bootstrap of a mean; no inference for tiny pilots."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float("nan"), float("nan")
    rng = np.random.default_rng(42)
    starts = rng.integers(0, len(x), size=(draws, int(np.ceil(len(x) / block))))
    positions = ((starts[:, :, None] + np.arange(block)) % len(x)).reshape(draws, -1)[:, : len(x)]
    low, high = np.quantile(x[positions].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def analyze(output: Path):
    output = Path(output)
    risk = pd.read_csv(output / "covariance_probes.csv", parse_dates=["date"])
    risk["period"] = np.where(risk.date.dt.year == 2024, "validation_2024", "evaluation_2025_2026")
    intervals = []
    for (horizon, model, period), group in risk.groupby(["horizon", "model", "period"]):
        group = group.sort_values("date")
        for metric in ("matrix_score", "equal_ratio", "gmv_ratio", "random_ratio"):
            low, high = moving_block_interval(group[metric], block=5)
            intervals.append(
                {
                    "horizon": horizon,
                    "model": model,
                    "period": period,
                    "metric": metric,
                    "mean": group[metric].mean(),
                    "low95": low,
                    "high95": high,
                    "windows": len(group),
                }
            )
    pd.DataFrame(intervals).to_csv(output / "covariance_intervals.csv", index=False)
    predictions = pd.read_parquet(output / "predictions.parquet")
    per_year = []
    for year, group in predictions.groupby(predictions.date.dt.year):
        scores, _, _ = score_predictions(group)
        per_year.append(scores.assign(year=year))
    pd.concat(per_year, ignore_index=True).to_csv(output / "yearly_scores.csv", index=False)
    coefficients = []
    for file in sorted((output / "models").glob("*.joblib")):
        fitted = joblib.load(file)
        if not hasattr(fitted, "features") or not hasattr(fitted.model[-1], "coef_"):
            continue
        for feature, coefficient in zip(fitted.features, fitted.model[-1].coef_, strict=True):
            coefficients.append(
                {
                    "model": file.stem,
                    "feature": feature,
                    "standardized_coefficient": float(coefficient),
                }
            )
    pd.DataFrame(coefficients).to_csv(output / "feature_coefficients.csv", index=False)
    lake = output / "inputs"
    daily = pd.read_parquet(lake / "bars_1d/bars_1d.parquet")
    universe = pd.read_parquet(lake / "universe/universe.parquet")
    macro = pd.concat(
        [pd.read_parquet(p) for p in (lake / "macro_daily").glob("*.parquet")], ignore_index=True
    )
    panel = daily_panel(daily, universe, 3)
    sessions = pd.DatetimeIndex(sorted(panel.date.unique()))
    macro_features = macro_asof(macro, sessions)
    macro_features[macro_features.date >= "2020-01-01"].isna().mean().rename(
        "missing_fraction"
    ).to_csv(output / "macro_missingness.csv")
    stock = panel[(panel.asset_class == "stock") & panel["var"].notna()]
    broad = common_predictions(predictions)
    audit = {
        "daily_stock_rows": len(stock),
        "daily_symbols": stock.symbol.nunique(),
        "evaluation_rows": broad.groupby(["task", "horizon"])
        .size()
        .rename("rows")
        .reset_index()
        .to_dict("records"),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "uncertainty": "5-probe circular block bootstrap; exploratory intervals; no multiple-selection adjustment",
    }
    (output / "analysis_manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    source = output / "sources/core/model_research/analysis.py"
    source.write_bytes(Path(__file__).read_bytes())
    client = MlflowClient(tracking_uri=f"sqlite:///{output.resolve() / 'mlflow.db'}")
    experiment = client.get_experiment_by_name("offline_model_research")
    run = client.create_run(
        experiment.experiment_id,
        tags={"mlflow.runName": "post_run_diagnostics", "research_only": "true"},
    )
    for name in (
        "covariance_intervals.csv",
        "yearly_scores.csv",
        "feature_coefficients.csv",
        "macro_missingness.csv",
        "analysis_manifest.json",
    ):
        client.log_artifact(run.info.run_id, str(output / name), artifact_path="analysis")
    client.set_terminated(run.info.run_id)
    print(pd.DataFrame(intervals).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    analyze(parser.parse_args().output)
