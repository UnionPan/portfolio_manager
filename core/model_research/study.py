"""Purged offline daily benchmarks and a separate local MLflow artifact store."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import cvxpy as cp
import joblib
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from scipy.linalg import cho_factor, cho_solve

from core import volmodels as vm
from core.model_research.data import daily_panel, feature_sets, macro_asof, mature_training
from core.model_research.models import fit_predict, risk_covariances
from core.voleval import diebold_mariano, qlike_rows


def daily_benchmark(daily, universe, macro, horizons=(3, 21), start="2024-01-01", step=63):
    predictions, fits = [], {}
    sessions = pd.DatetimeIndex(sorted(pd.to_datetime(daily.date).unique()))
    macro_features = macro_asof(macro, sessions)
    for horizon in horizons:
        panel = daily_panel(daily, universe, horizon).merge(macro_features, on="date", how="left")
        panel = panel[panel.asset_class == "stock"].replace([np.inf, -np.inf], np.nan)
        sets = feature_sets(panel)
        test_dates = sessions[sessions >= pd.Timestamp(start)]
        specs = [
            ("ridge_har", "har", "ridge"),
            ("ridge_context", "context", "ridge"),
            ("sector_context", "context", "sector_ridge"),
            ("ridge_financial", "financial", "ridge"),
            ("ridge_economic", "economic", "ridge"),
            ("boost_financial", "financial", "boost"),
        ]
        for i in range(0, len(test_dates), step):
            dates = test_dates[i : i + step]
            train = mature_training(panel, dates[0]).dropna(subset=[*vm.FEATURES, "target"])
            test = panel[panel.date.isin(dates)].dropna(subset=list(vm.FEATURES))
            if test.empty or len(train) < 500:
                continue
            print(
                f"daily H={horizon} block={dates[0].date()} train={len(train)} test={len(test)}",
                flush=True,
            )
            base = test[["date", "symbol", "sector", "label_end"]].assign(
                horizon=horizon, task="vol", target=test.target
            )
            sectors = universe.set_index("symbol").sector.to_dict()
            predictions.append(base.assign(model="ewma", forecast=test.ewma))
            for pooling in ("stock", "shrunk", "sector"):
                fitted = vm.fit_har(train, sectors, pooling=pooling)
                name = f"har_{pooling}"
                predictions.append(base.assign(model=name, forecast=fitted.predict(test)))
                fits[(horizon, "vol", name)] = fitted
            for name, feature_set, kind in specs:
                forecast, fitted = fit_predict(train, test, sets[feature_set], "vol", kind)
                predictions.append(base.assign(model=name, forecast=forecast))
                fits[(horizon, "vol", name)] = fitted
            return_train = train.dropna(subset=["return_target"])
            return_test = test
            base = return_test[["date", "symbol", "sector", "label_end"]].assign(
                horizon=horizon, task="return", target=return_test.return_target
            )
            predictions.append(base.assign(model="zero", forecast=0.0))
            means = return_train.groupby("symbol").return_target.agg(["mean", "count"])
            shrunk = means["mean"] * means["count"] / (means["count"] + 1000.0)
            predictions.append(
                base.assign(model="historical", forecast=return_test.symbol.map(shrunk).fillna(0))
            )
            return_specs = [
                ("ridge_signal", "return", "ridge"),
                ("sector_signal", "return", "sector_ridge"),
                ("ridge_macro", "economic", "ridge"),
                ("boost_signal", "return", "boost"),
            ]
            for name, feature_set, kind in return_specs:
                features = tuple(dict.fromkeys((*sets[feature_set], *sets["return"])))
                forecast, fitted = fit_predict(return_train, return_test, features, "return", kind)
                predictions.append(base.assign(model=name, forecast=forecast))
                fits[(horizon, "return", name)] = fitted
    if not predictions:
        raise ValueError("no eligible daily test blocks")
    return pd.concat(predictions, ignore_index=True), fits


def common_predictions(predictions):
    """Each task/horizon comparison uses all models' finite forecasts on identical rows."""
    keys = ["task", "horizon", "date", "symbol"]
    finite = predictions[np.isfinite(predictions.forecast) & np.isfinite(predictions.target)].copy()
    required = predictions.groupby(["task", "horizon"]).model.nunique()
    counts = finite.groupby(keys).model.nunique().rename("available").reset_index()
    counts["required"] = [
        required.loc[(t, h)] for t, h in zip(counts.task, counts.horizon, strict=True)
    ]
    return finite.merge(counts[counts.available == counts.required][keys], on=keys, how="inner")


def score_predictions(predictions):
    frame = common_predictions(predictions)
    frame["period"] = np.where(
        frame.date.dt.year == 2024, "validation_2024", "evaluation_2025_2026"
    )
    rows, sectors, comparisons = [], [], []
    for (task, horizon, period, model), group in frame.groupby(
        ["task", "horizon", "period", "model"]
    ):
        row = {
            "task": task,
            "horizon": horizon,
            "period": period,
            "model": model,
            "rows": len(group),
            "sessions": group.date.dt.normalize().nunique(),
        }
        if task == "vol":
            row.update(
                qlike=vm.qlike(group.target, group.forecast),
                calibration=float(
                    np.mean(
                        group.target.clip(lower=vm.VAR_FLOOR)
                        / group.forecast.clip(lower=vm.VAR_FLOOR)
                    )
                ),
            )
        else:
            row["mse"] = float(np.mean((group.target - group.forecast) ** 2))
            row["r2_vs_zero"] = 1 - row["mse"] / float(np.mean(group.target**2))
            row["rank_ic"] = float(
                group.groupby("date")[["target", "forecast"]]
                .apply(
                    lambda g: (
                        g.target.corr(g.forecast, method="spearman")
                        if g.forecast.nunique() > 1
                        else np.nan
                    )
                )
                .mean()
            )
            row["forecast_mean"] = float(group.forecast.mean())
        rows.append(row)
        for sector, subset in group.groupby("sector") if "sector" in group else []:
            sectors.append(
                {
                    **row,
                    "sector": sector,
                    "rows": len(subset),
                    "loss": vm.qlike(subset.target, subset.forecast)
                    if task == "vol"
                    else float(np.mean((subset.target - subset.forecast) ** 2)),
                }
            )
    for (task, horizon, period), group in frame.groupby(["task", "horizon", "period"]):
        baseline = "har_shrunk" if task == "vol" else "zero"
        wide = group.pivot(index=["date", "symbol"], columns="model", values="forecast")
        target = (
            group.drop_duplicates(["date", "symbol"])
            .set_index(["date", "symbol"])
            .target.reindex(wide.index)
        )
        if baseline not in wide:
            continue

        def loss(x, target=target, task=task):
            return (
                qlike_rows(target, x) if task == "vol" else (target.to_numpy() - x.to_numpy()) ** 2
            )

        for model in wide:
            if model == baseline:
                continue
            result = diebold_mariano(
                loss(wide[model]),
                loss(wide[baseline]),
                wide.index.get_level_values("date").normalize(),
                horizon=horizon,
            )
            comparisons.append(
                {
                    "task": task,
                    "horizon": horizon,
                    "period": period,
                    "model": model,
                    "baseline": baseline,
                    **result,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(sectors), pd.DataFrame(comparisons)


def covariance_score(matrix: np.ndarray, innovation: np.ndarray) -> float:
    """Gaussian matrix score via Cholesky; rejects invalid covariance explicitly."""
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
        raise ValueError("finite symmetric positive definite covariance required")
    try:
        factor, lower = cho_factor(matrix, lower=True, check_finite=True)
    except np.linalg.LinAlgError as error:
        raise ValueError("positive definite covariance required") from error
    logdet = 2 * np.log(factor.diagonal()).sum()
    score = (logdet + innovation @ cho_solve((factor, lower), innovation)) / len(innovation)
    if not np.isfinite(score):
        raise ValueError("nonfinite covariance score")
    return float(score)


def covariance_benchmark(daily, universe, predictions, macro):
    sectors = universe.set_index("symbol").sector.to_dict()
    price = daily.pivot(index="date", columns="symbol", values="close").sort_index()
    price.index = pd.to_datetime(price.index)
    returns = price.pct_change(fill_method=None)
    volume = daily.pivot(index="date", columns="symbol", values="volume").reindex(price.index)
    stocks = set(universe.loc[universe.asset_class == "stock", "symbol"])
    macro_features = macro_asof(macro, price.index).set_index("date")
    macro_changes = macro_features[[c for c in macro_features if c.startswith("change21_")]]
    forecasts = predictions[predictions.task == "vol"].pivot(
        index=["horizon", "date", "symbol"], columns="model", values="forecast"
    )
    output = []
    for horizon in sorted(predictions.horizon.unique()):
        available = predictions[predictions.horizon == horizon].date.unique()
        positions = [price.index.get_loc(pd.Timestamp(d)) for d in sorted(available)]
        for pos in positions[:: max(horizon, 5)]:
            if pos < 252 or pos + 1 + horizon >= len(price):
                continue
            date = price.index[pos]
            history = returns.iloc[pos - 251 : pos + 1]
            eligible = [s for s in history if s in stocks and history[s].notna().all()]
            eligible = (
                volume.iloc[pos - 251 : pos + 1][eligible].median().nlargest(40).index.tolist()
            )
            f = forecasts.loc[(horizon, date)].reindex(eligible)
            # Only contemporaneously available forecasts enter eligibility.
            names = [
                s
                for s in eligible
                if f.loc[s, ["har_shrunk", "ridge_financial", "boost_financial"]].notna().all()
            ]
            if len(names) < 10:
                continue
            held_prices = price.iloc[pos + 1 : pos + horizon + 2][names]
            if held_prices.isna().any().any():
                output.append(
                    {"date": date, "horizon": horizon, "model": "coverage_failure", "n": len(names)}
                )
                continue
            history = history[names]
            realized = (held_prices.iloc[-1] / held_prices.iloc[0] - 1).to_numpy()
            # Center by a past-only estimated horizon mean, not by future realized means.
            mean = horizon * history.mean().to_numpy() * 0.5
            innovation = realized - mean
            candidates = risk_covariances(
                history, sectors, horizon, f.loc[names, "har_shrunk"].to_numpy(), macro_changes
            )
            base_correlation = candidates["vol_scaled"] / np.outer(
                np.sqrt(f.loc[names, "har_shrunk"]), np.sqrt(f.loc[names, "har_shrunk"])
            )
            candidates["har_scaled"] = candidates.pop("vol_scaled")
            for name in ("ridge_financial", "boost_financial"):
                std = np.sqrt(f.loc[names, name].to_numpy())
                candidates[f"{name}_scaled"] = base_correlation * np.outer(std, std)
            rng = np.random.default_rng(42)
            random_weights = rng.dirichlet(np.ones(len(names)), size=10)
            for name, matrix in candidates.items():
                score = covariance_score(matrix, innovation)
                variable = cp.Variable(len(names))
                problem = cp.Problem(
                    cp.Minimize(cp.quad_form(variable, cp.psd_wrap(matrix))),
                    [cp.sum(variable) == 1, variable >= 0, variable <= 0.15],
                )
                problem.solve(solver="CLARABEL")
                if problem.status not in ("optimal", "optimal_inaccurate"):
                    raise RuntimeError(f"risk probe optimization failed: {problem.status}")
                probes = {"equal": np.full(len(names), 1 / len(names)), "gmv": variable.value}
                row = {
                    "date": date,
                    "horizon": horizon,
                    "model": name,
                    "n": len(names),
                    "matrix_score": score,
                    "condition": np.linalg.cond(matrix),
                }
                for probe, weights in probes.items():
                    row[f"{probe}_ratio"] = (weights @ innovation) ** 2 / (
                        weights @ matrix @ weights
                    )
                ratios = (random_weights @ innovation) ** 2 / np.einsum(
                    "ij,jk,ik->i", random_weights, matrix, random_weights
                )
                row["random_ratio"] = float(ratios.mean())
                output.append(row)
    return pd.DataFrame(output)


def save_study(output: Path, predictions: pd.DataFrame, manifest: dict, fits: dict | None = None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    scores, sector_scores, comparisons = score_predictions(predictions)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    scores.to_csv(output / "scores.csv", index=False)
    sector_scores.to_csv(output / "sector_scores.csv", index=False)
    comparisons.to_csv(output / "comparisons.csv", index=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    client = MlflowClient(tracking_uri=f"sqlite:///{output / 'mlflow.db'}")
    experiment_id = client.create_experiment(
        "offline_model_research", artifact_location=(output / "mlartifacts").as_uri()
    )
    for (task, horizon, model), group in scores.groupby(["task", "horizon", "model"]):
        run = client.create_run(
            experiment_id,
            tags={"mlflow.runName": f"{task}_H{horizon}_{model}", "research_only": "true"},
        )
        run_id = run.info.run_id
        client.log_param(run_id, "horizon", int(horizon))
        client.log_param(run_id, "model", model)
        client.log_param(run_id, "task", task)
        client.log_param(run_id, "seed", 42)
        for row in group.to_dict("records"):
            for metric in ("qlike", "calibration", "mse", "r2_vs_zero", "rank_ic"):
                value = row.get(metric)
                if value is not None and np.isfinite(value):
                    client.log_metric(run_id, f"{row['period']}_{metric}", float(value))
        fitted = (fits or {}).get((horizon, task, model))
        if fitted is not None:
            model_dir = output / "models"
            model_dir.mkdir(exist_ok=True)
            path = model_dir / f"{task}_H{horizon}_{model}.joblib"
            joblib.dump(fitted, path)
            client.log_artifact(run_id, str(path), artifact_path="model")
        client.log_artifact(run_id, str(output / "manifest.json"))
        client.set_terminated(run_id)
    return {
        "predictions": str(output / "predictions.parquet"),
        "tracking_uri": f"sqlite:///{output / 'mlflow.db'}",
    }


def input_manifest(files: list[Path]) -> dict:
    from importlib.metadata import version

    return {
        "inputs": [
            {
                "path": str(p),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
            }
            for p in files
        ],
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "mlflow", "cvxpy")},
        "seed": 42,
        "horizons": [3, 21],
        "lag": 1,
        "refit_sessions": 63,
        "return_units": "split-adjusted price returns; dividends unavailable",
        "universe": "current snapshot; historical survivorship and membership not reconstructed",
        "covariance": "daily-to-horizon scaling approximation; not a strategy PnL backtest",
        "split": "2024 validation; 2025-2026 retrospective suffix; fixed hyperparameters",
        "date_only_macro": "release on t available to next-morning decision; not same-day hour precision",
    }
