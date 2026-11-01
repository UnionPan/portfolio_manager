"""Run with: uv run python -m core.model_research.runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from mlflow.tracking import MlflowClient

from core.model_research.data import FINANCIAL_IDS
from core.model_research.pilots import frequency_benchmark, quote_benchmark
from core.model_research.study import (
    covariance_benchmark,
    daily_benchmark,
    input_manifest,
    save_study,
    score_predictions,
)


def freeze_inputs(lake: Path, output: Path, pilots: bool = True) -> tuple[Path, dict]:
    files = [lake / "bars_1d/bars_1d.parquet", lake / "universe/universe.parquet"]
    files += [lake / f"macro_daily/{s}.parquet" for s in (*FINANCIAL_IDS, "CPIAUCSL", "PAYEMS")]
    if pilots:
        files += sorted((lake / "bars_1m").rglob("*.parquet"))
        files += sorted((lake / "quotes").rglob("*.parquet"))
    manifest = input_manifest(files)
    destination = output / "inputs"
    for file, metadata in zip(files, manifest["inputs"], strict=True):
        target = destination / file.relative_to(lake)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != metadata["sha256"]:
            raise RuntimeError(f"input changed while freezing: {file}")
        target.chmod(0o444)
        metadata["frozen_path"] = str(target)
    sources = [
        *Path("core/model_research").glob("*.py"),
        Path("core/volmodels.py"),
        Path("core/voleval.py"),
    ]
    manifest["sources"] = []
    for source in sources:
        target = output / "sources" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest["sources"].append(
            {"path": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        )
    return destination, manifest


def _pilot_artifacts(output, name, predictions, diagnostics, tracking_uri):
    folder = output / name
    folder.mkdir()
    predictions.to_parquet(folder / "predictions.parquet", index=False)
    scores, sectors, comparisons = score_predictions(predictions)
    scores.to_csv(folder / "scores.csv", index=False)
    sectors.to_csv(folder / "sector_scores.csv", index=False)
    comparisons.to_csv(folder / "comparisons.csv", index=False)
    (folder / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, default=str) + "\n")
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("offline_model_research")
    run = client.create_run(
        experiment.experiment_id,
        tags={"mlflow.runName": name, "research_only": "true", "pilot": "true"},
    )
    for file in folder.iterdir():
        client.log_artifact(run.info.run_id, str(file), artifact_path=name)
    client.set_terminated(run.info.run_id)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake", type=Path, default=Path("data/lake"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--step", type=int, default=63)
    parser.add_argument("--daily-only", action="store_true")
    args = parser.parse_args()
    if args.step < 1:
        parser.error("--step must be positive")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = (args.output or Path("data/cache/model_research") / stamp).resolve()
    output.mkdir(parents=True, exist_ok=False)
    lake, manifest = freeze_inputs(args.lake, output, not args.daily_only)
    manifest.update(start=args.start, refit_sessions=args.step, created_at=stamp)
    daily = pd.read_parquet(lake / "bars_1d/bars_1d.parquet")
    universe = pd.read_parquet(lake / "universe/universe.parquet")
    macro = pd.concat(
        [pd.read_parquet(p) for p in sorted((lake / "macro_daily").glob("*.parquet"))],
        ignore_index=True,
    )
    predictions, fits = daily_benchmark(daily, universe, macro, start=args.start, step=args.step)
    result = save_study(output, predictions, manifest, fits)
    print(f"daily artifacts: {output}", flush=True)
    covariance = covariance_benchmark(daily, universe, predictions, macro)
    covariance.to_csv(output / "covariance_probes.csv", index=False)
    numeric = ["matrix_score", "equal_ratio", "gmv_ratio", "random_ratio", "condition"]
    summary = covariance.groupby(["horizon", "model"])[numeric].mean()
    summary.to_csv(output / "covariance_scores.csv")
    print(summary.to_string(), flush=True)
    client = MlflowClient(tracking_uri=result["tracking_uri"])
    experiment = client.get_experiment_by_name("offline_model_research")
    run = client.create_run(
        experiment.experiment_id,
        tags={"mlflow.runName": "covariance_risk_probes", "research_only": "true"},
    )
    client.log_artifact(run.info.run_id, str(output / "covariance_probes.csv"))
    client.log_artifact(run.info.run_id, str(output / "covariance_scores.csv"))
    client.set_terminated(run.info.run_id)
    if not args.daily_only:
        minutes = pd.concat(
            [pd.read_parquet(p) for p in sorted((lake / "bars_1m").rglob("*.parquet"))],
            ignore_index=True,
        )
        minutes = minutes[minutes.session == "reg"]
        frequency, info = frequency_benchmark(minutes, daily, universe)
        print(
            _pilot_artifacts(
                output, "frequency", frequency, info, result["tracking_uri"]
            ).to_string(index=False),
            flush=True,
        )
        quotes = pd.concat(
            [pd.read_parquet(p) for p in sorted((lake / "quotes").rglob("*.parquet"))],
            ignore_index=True,
        )
        quote_predictions, info = quote_benchmark(quotes, universe)
        print(
            _pilot_artifacts(
                output, "quotes", quote_predictions, info, result["tracking_uri"]
            ).to_string(index=False),
            flush=True,
        )
    scores = pd.read_csv(output / "scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for axis, horizon in zip(axes, (3, 21), strict=True):
        view = scores[(scores.task == "vol") & (scores.horizon == horizon)]
        view.pivot(index="model", columns="period", values="qlike").plot.barh(
            ax=axis, color=["#238b72", "#c95b68"]
        )
        axis.set_title(f"H={horizon}: variance proxy QLIKE")
        axis.set_xlabel("Lower is better")
        axis.set_ylabel("")
        axis.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2)
    fig.savefig(output / "volatility_scores.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps({"output": str(output), **result}), flush=True)


if __name__ == "__main__":
    main()
