"""Small regularized models and PSD covariance candidates for offline studies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core.volmodels import VAR_FLOOR


@dataclass(frozen=True)
class ResearchFit:
    features: tuple[str, ...]
    task: str
    model: object
    smear: float
    sectors: dict

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        def prediction(model, smear, x):
            raw = model.predict(x[list(self.features)])
            if self.task == "vol":
                return np.exp(np.clip(raw, -25, 5)) * smear if smear > 0 else raw * -smear
            return raw

        result = prediction(self.model, self.smear, frame)
        for sector, (model, smear, weight) in self.sectors.items():
            mask = (frame.sector == sector).to_numpy()
            if mask.any():
                result[mask] = (1 - weight) * result[mask] + weight * prediction(
                    model, smear, frame.loc[mask]
                )
        return np.maximum(result, VAR_FLOOR) if self.task == "vol" else result


def _fit(frame, features, task, kind):
    target = frame.target if task == "vol" else frame.return_target
    if kind == "boost":
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            HistGradientBoostingRegressor(
                loss="gamma" if task == "vol" else "squared_error",
                max_iter=60,
                max_leaf_nodes=7,
                min_samples_leaf=200,
                learning_rate=0.05,
                l2_regularization=5.0,
                early_stopping=False,
                random_state=42,
            ),
        )
        scale = float(target.mean()) if task == "vol" else 1.0
        # Gamma boosting is scale invariant; normalization improves numeric conditioning.
        model.fit(frame[list(features)], target / scale)
        return model, -scale if task == "vol" else 0.0
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=100.0),
    )
    y = np.log(target.clip(lower=VAR_FLOOR)) if task == "vol" else target
    model.fit(frame[list(features)], y)
    smear = (
        float(np.mean(np.exp(y - model.predict(frame[list(features)])))) if task == "vol" else 0.0
    )
    return model, smear


def fit_predict(
    train: pd.DataFrame, test: pd.DataFrame, features: list | tuple, task: str, kind: str
) -> tuple[np.ndarray, ResearchFit]:
    if task not in ("vol", "return") or kind not in ("ridge", "sector_ridge", "boost"):
        raise ValueError("unknown research task or model")
    label = "target" if task == "vol" else "return_target"
    frame = train.dropna(subset=[label])
    if frame.empty or not features:
        raise ValueError("nonempty training labels and features required")
    model, smear = _fit(frame, features, task, kind)
    sector_models = {}
    if kind == "sector_ridge":
        for sector, subset in frame.groupby("sector"):
            sessions = subset.date.nunique()
            if sessions >= 250:
                local, local_smear = _fit(subset, features, task, "ridge")
                sector_models[sector] = (local, local_smear, sessions / (sessions + 500.0))
    fitted = ResearchFit(tuple(features), task, model, smear, sector_models)
    return fitted.predict(test), fitted


def factor_covariance(
    returns: pd.DataFrame, sectors: dict, macro: pd.DataFrame | None = None
) -> np.ndarray:
    market = returns.mean(axis=1).rename("market")
    factors = pd.concat(
        [market, returns.T.groupby([sectors.get(s, "Unknown") for s in returns]).mean().T], axis=1
    )
    if macro is not None:
        aligned = macro.reindex(returns.index).replace([np.inf, -np.inf], np.nan)
        factors = pd.concat([factors, aligned], axis=1)
    values = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()).fit_transform(
        factors
    )
    regressor = Ridge(alpha=10.0).fit(values, returns.to_numpy())
    residual = returns.to_numpy() - regressor.predict(values)
    factor_cov = LedoitWolf().fit(values).covariance_
    systematic = regressor.coef_ @ factor_cov @ regressor.coef_.T
    idiosyncratic = np.maximum(residual.var(axis=0, ddof=1), VAR_FLOOR)
    return systematic + np.diag(idiosyncratic)


def risk_covariances(
    returns: pd.DataFrame,
    sectors: dict,
    horizon: int,
    forecast_variance: np.ndarray,
    macro: pd.DataFrame | None = None,
) -> dict[str, np.ndarray]:
    if horizon < 1 or len(returns) < 20 or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("positive horizon and complete finite return history required")
    variance = np.asarray(forecast_variance, dtype=float)
    if (
        variance.shape != (returns.shape[1],)
        or not np.isfinite(variance).all()
        or (variance <= 0).any()
    ):
        raise ValueError("positive aligned variance forecasts required")
    daily = LedoitWolf().fit(returns).covariance_ + np.eye(returns.shape[1]) * VAR_FLOOR
    std = np.sqrt(np.diag(daily))
    correlation = daily / np.outer(std, std)
    predicted_std = np.sqrt(variance)
    result = {
        "lw": horizon * daily,
        "sector_factor": horizon * factor_covariance(returns, sectors),
        "vol_scaled": correlation * np.outer(predicted_std, predicted_std),
    }
    if macro is not None:
        result["macro_factor"] = horizon * factor_covariance(returns, sectors, macro)
    return result
