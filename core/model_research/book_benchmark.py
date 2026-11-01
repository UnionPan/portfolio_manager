"""FI-2010 event-direction pilot; normalized books, not a physical-return backtest."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATASET = "https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649"
ARCHIVE = "https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip"
TRAIN = "Train_Dst_NoAuction_DecPre_CF_7.txt"
TEST = {
    8: "Test_Dst_NoAuction_DecPre_CF_7.txt",
    9: "Test_Dst_NoAuction_DecPre_CF_8.txt",
    10: "Test_Dst_NoAuction_DecPre_CF_9.txt",
}


def read_benchmark(path: Path, member: str) -> tuple[np.ndarray, np.ndarray]:
    """Read only the contemporaneous 40 book features and five label rows."""
    with ZipFile(path) as archive:
        if archive.getinfo(member).file_size > 700_000_000:
            raise ValueError("benchmark member exceeds bounded size")
        features, labels, row_count = [], [], 0
        with archive.open(member) as stream:
            for row_count, line in enumerate(stream, start=1):
                if row_count <= 40 or row_count >= 145:
                    values = np.fromstring(line.decode("ascii"), sep=" ", dtype=np.float32)
                    if len(values) > 400_000 or not np.isfinite(values).all():
                        raise ValueError("finite bounded numeric benchmark rows required")
                    (features if row_count <= 40 else labels).append(values)
        if row_count != 149:
            raise ValueError("FI-2010 requires exactly 149 feature/label rows")
    x, y = np.vstack(features).T, np.vstack(labels).T
    if x.shape[0] != y.shape[0] or not np.isin(y, [1, 2, 3]).all():
        raise ValueError("aligned FI-2010 labels must be 1, 2, or 3")
    return x.copy(), y.astype(np.int8)


def fit_book_models(features, target, stride=5, purge=100):
    """Fixed model choices, temporal thinning and conservative terminal purge.

    Original instrument boundaries and publication-time normalization metadata
    are unavailable. This reproduces a published fold, not a PIT trading ledger.
    """
    if stride < 1 or purge < 1 or len(features) <= purge or set(np.unique(target)) != {1, 2, 3}:
        raise ValueError("positive stride/purge and three-class training history required")
    x, y = features[:-purge:stride], target[:-purge:stride]

    def logistic():
        return LogisticRegression(C=0.1, max_iter=500, random_state=42)

    models = {
        "prior": DummyClassifier(strategy="prior"),
        "logistic_top": make_pipeline(
            ColumnTransformer([("top", StandardScaler(), slice(0, 4))]), logistic()
        ),
        "logistic_depth": make_pipeline(StandardScaler(), logistic()),
        "boost_depth": make_pipeline(
            StandardScaler(),
            HistGradientBoostingClassifier(
                max_iter=60,
                max_leaf_nodes=7,
                min_samples_leaf=200,
                learning_rate=0.05,
                l2_regularization=5.0,
                early_stopping=False,
                random_state=42,
            ),
        ),
    }
    return {name: model.fit(x, y) for name, model in models.items()}


def score_book_models(models, features, target):
    scores, forecasts = [], []
    for name, model in models.items():
        probability = model.predict_proba(features)
        classes = model.classes_
        predicted = classes[probability.argmax(axis=1)]
        one_hot = (target[:, None] == classes[None, :]).astype(float)
        scores.append(
            {
                "model": name,
                "rows": len(target),
                "log_loss": log_loss(target, probability, labels=classes),
                "macro_f1": f1_score(
                    target, predicted, average="macro", labels=classes, zero_division=0
                ),
                "balanced_accuracy": balanced_accuracy_score(target, predicted),
                "accuracy": accuracy_score(target, predicted),
                "brier": float(np.mean(np.sum((one_hot - probability) ** 2, axis=1))),
            }
        )
        forecasts.append(
            pd.DataFrame(
                {
                    "observation": np.arange(len(target)),
                    "model": name,
                    "target": target,
                    "p_up": probability[:, np.flatnonzero(classes == 1)[0]],
                    "p_flat": probability[:, np.flatnonzero(classes == 2)[0]],
                    "p_down": probability[:, np.flatnonzero(classes == 3)[0]],
                }
            )
        )
    return pd.DataFrame(scores), pd.concat(forecasts, ignore_index=True)


def run_book_study(archive: Path, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    train_x, train_labels = read_benchmark(archive, TRAIN)
    days = {day: read_benchmark(archive, member) for day, member in TEST.items()}
    manifest = {
        "dataset": DATASET,
        "archive_source": ARCHIVE,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "archive_path": str(archive.resolve()),
        "licence": "CC BY 4.0, confirmed in official dataset metadata",
        "attribution": "Ntakaris, Magris, Kanniainen, Gabbouj and Iosifidis; subset supplied by DeepLOB authors",
        "features": "first 40 decimal-normalized contemporaneous ten-level book features; engineered rows excluded",
        "horizons": [10, 50],
        "units": "published benchmark observation steps, not seconds or session days",
        "train_days": [1, 2, 3, 4, 5, 6, 7],
        "validation_days": [8],
        "test_days": [9, 10],
        "train_stride": 5,
        "terminal_purge": 100,
        "seed": 42,
        "limitations": "normalized historical Nordic equity benchmark; no physical OFI, dollar-return targets, symbol/session boundary reconstruction or execution simulation",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {package: version(package) for package in ("numpy", "scikit-learn", "mlflow")},
    }
    metadata = archive.parent / "dataset_metadata.json"
    if metadata.exists():
        manifest["official_metadata_sha256"] = hashlib.sha256(metadata.read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "book_benchmark.py").write_bytes(Path(__file__).read_bytes())
    client = MlflowClient(tracking_uri=f"sqlite:///{output.resolve() / 'mlflow.db'}")
    experiment = client.create_experiment(
        "equity_book_direction_pilot", artifact_location=(output.resolve() / "mlartifacts").as_uri()
    )
    all_scores, all_forecasts, all_summary = [], [], []
    for horizon, column in [(10, 0), (50, 3)]:
        models = fit_book_models(train_x, train_labels[:, column])
        for day, (features, labels) in days.items():
            scores, forecasts = score_book_models(models, features, labels[:, column])
            all_scores.append(
                scores.assign(horizon=horizon, day=day, period="validation" if day == 8 else "test")
            )
            all_forecasts.append(forecasts.assign(horizon=horizon, day=day))
        test_features = np.vstack([days[day][0] for day in (9, 10)])
        test_labels = np.concatenate([days[day][1][:, column] for day in (9, 10)])
        summary, _ = score_book_models(models, test_features, test_labels)
        all_summary.append(summary.assign(horizon=horizon, period="test_days9_10"))
        for name, model in models.items():
            file = output / f"H{horizon}_{name}.joblib"
            joblib.dump(model, file)
            run = client.create_run(
                experiment,
                tags={
                    "mlflow.runName": f"H{horizon}_{name}",
                    "research_only": "true",
                    "normalized_book_benchmark": "true",
                },
            )
            client.log_param(run.info.run_id, "horizon", horizon)
            client.log_param(run.info.run_id, "training_stride", 5)
            client.log_artifact(run.info.run_id, str(file))
            client.log_artifact(run.info.run_id, str(output / "manifest.json"))
            for scores in all_scores[-3:]:
                row = scores[scores.model == name].iloc[0]
                for metric in ("log_loss", "macro_f1", "brier"):
                    client.log_metric(run.info.run_id, f"day{row.day}_{metric}", float(row[metric]))
            row = summary[summary.model == name].iloc[0]
            for metric in ("log_loss", "macro_f1", "balanced_accuracy"):
                client.log_metric(run.info.run_id, f"test_{metric}", float(row[metric]))
            client.set_terminated(run.info.run_id)
    pd.concat(all_scores, ignore_index=True).to_csv(output / "scores.csv", index=False)
    pd.concat(all_forecasts, ignore_index=True).to_parquet(
        output / "predictions.parquet", index=False
    )
    pd.concat(all_summary, ignore_index=True).to_csv(output / "test_summary.csv", index=False)
    print(pd.concat(all_scores, ignore_index=True).round(5).to_string(index=False), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    run_book_study(arguments.archive, arguments.output)
