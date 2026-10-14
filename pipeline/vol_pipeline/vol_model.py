"""The registered model "vol-har" (every holding horizon) as an MLflow pyfunc (models-from-code).

MLflow stores this file with each model version, together with a copy of
core/volmodels.py packaged as `volcore` (code_paths) and the fitted
coefficients (artifact "coefs"), so a version keeps predicting the same way
after the repo changes. The copy has its own package name so it never
collides with the `core` package of whatever process loads the model.

    model = mlflow.pyfunc.load_model("models:/vol-har@champion")
    model.predict(daily_bars, params={"horizon": 5})   # symbol, date, open, high, low, close, volume
    # -> one row per symbol: date (last session used), var_d, var_w, var_m,
    #    forecast_var (total over the next `horizon` sessions), forecast_vol (annualized), horizon
    # Any horizon between the shortest and longest trained one; the default is model_config's.
    # About two months of bars per symbol are enough (the latest features need a month).
"""

from __future__ import annotations

from typing import Any

import mlflow
import pandas as pd


class VolForecaster(mlflow.pyfunc.PythonModel):
    def load_context(self, context: Any) -> None:
        from volcore import volmodels

        self.vm = volmodels
        self.default_horizon = int(context.model_config["default_horizon"])
        self.fit = volmodels.HarFit(pd.read_parquet(context.artifacts["coefs"]),
                                    pooling=context.model_config["pooling"])

    def predict(self, context: Any, model_input: pd.DataFrame,
                params: dict[str, Any] | None = None) -> pd.DataFrame:
        horizon = int((params or {}).get("horizon", self.default_horizon))
        return self.vm.forecast_latest(self.fit, model_input, horizon).assign(horizon=horizon)


mlflow.models.set_model(VolForecaster())
