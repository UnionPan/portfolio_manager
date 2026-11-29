"""Model serving (app/backend/serving.py) against a throwaway MLflow: SQLite registry, local files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

from app.backend import vol  # noqa: E402
from app.backend.serving import ModelServer, Served, ServingError  # noqa: E402


class Scale(mlflow.pyfunc.PythonModel):
    """A toy model: forecast_var = close x factor, one row per symbol on its last date."""

    def __init__(self, factor: float) -> None:
        self.factor = factor

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        last = model_input.sort_values("date").groupby("symbol").tail(1)
        return last.assign(forecast_var=last["close"] * self.factor, forecast_vol=0.2)[
            ["symbol", "date", "forecast_var", "forecast_vol"]]


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class Fixed:
    """A Connection that always points at one URI (or fails, like an unreachable server)."""

    def __init__(self, uri: str) -> None:
        self.target = uri
        self.down = False

    def uri(self) -> str:
        if self.down:
            raise ConnectionError("MLflow unreachable")
        return self.target


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.chdir(tmp_path)                       # local artifacts land under tmp_path
    mlflow.set_tracking_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)


def _register(factor: float, pooling: str) -> str:
    client = mlflow.MlflowClient()
    with mlflow.start_run():
        info = mlflow.pyfunc.log_model(name="model", python_model=Scale(factor), registered_model_name="toy",
                                       pip_requirements=[])
        pd.DataFrame({"symbol": ["A"], "factor": [factor]}).to_parquet("predictions.parquet")
        mlflow.log_artifact("predictions.parquet", "backtest")
    version = str(info.registered_model_version)
    client.set_model_version_tag("toy", version, "pooling", pooling)
    client.set_registered_model_alias("toy", "champion", version)
    return version


BARS = pd.DataFrame({"symbol": ["A", "A", "B"], "date": pd.to_datetime(["2026-10-08", "2026-10-09", "2026-10-09"]),
                     "close": [1.0, 2.0, 3.0]})


def test_serves_the_champion_and_follows_the_alias(registry: str, tmp_path: Path) -> None:
    v1 = _register(10.0, "shrunk")
    clock, conn = Clock(), Fixed(registry)
    server = ModelServer(cache_dir=tmp_path / "cache", recheck_seconds=60, connection=conn, clock=clock)
    served = server.champion("toy")
    assert served.version == v1 and served.tags["pooling"] == "shrunk" and served.source == "mlflow"
    assert served.model.predict(BARS).set_index("symbol")["forecast_var"].to_dict() == {"A": 20.0, "B": 30.0}
    assert (tmp_path / "cache" / "toy" / f"v{v1}" / "model" / "MLmodel").exists()

    v2 = _register(100.0, "sector")                   # training promotes a new version
    assert server.champion("toy").version == v1       # within the recheck interval: no lookup
    clock.t += 61
    assert server.champion("toy").version == v2       # picked up without a restart

    backtest = pd.read_parquet(server.run_artifact("toy", "backtest/predictions.parquet"))
    assert backtest["factor"].iloc[0] == 100.0        # the champion's own training run


def test_serves_the_cached_version_when_mlflow_is_down(registry: str, tmp_path: Path) -> None:
    version = _register(10.0, "shrunk")
    conn = Fixed(registry)
    ModelServer(cache_dir=tmp_path / "cache", connection=conn).champion("toy")
    conn.down = True                                  # a new process, MLflow unreachable
    fresh = ModelServer(cache_dir=tmp_path / "cache", connection=conn)
    served = fresh.champion("toy")
    assert served.version == version and served.source == "cache"
    assert fresh.status()["toy"]["error"] == "MLflow unreachable"
    with pytest.raises(ServingError, match="never-seen"):
        fresh.champion("never-seen")


def test_served_source_puts_the_champion_next_to_ewma() -> None:
    seen: list[tuple[int, int]] = []

    class Model:
        def predict(self, daily: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
            h = params["horizon"]
            seen.append((h, daily["date"].nunique()))
            last = daily[daily["date"] == daily["date"].max()]
            return pd.DataFrame({"symbol": last["symbol"].unique(), "date": daily["date"].max(),
                                 "forecast_var": 0.01 * h, "forecast_vol": 0.3, "horizon": h})

    class Server:
        def champion(self, name: str) -> Served:
            if name != "vol-har":
                raise ServingError(f"{name}: none")
            return Served(name, "7", Model(), {"pooling": "sector"}, "run", "mlflow", 0.0)

        def status(self) -> dict:
            return {}

    rng = pd.bdate_range("2026-05-01", periods=90)
    daily = pd.concat([pd.DataFrame({"symbol": s, "date": rng, "open": 100.0, "high": 101.0 + i, "low": 99.0,
                                     "close": 100.5, "volume": 1000}) for i, s in enumerate(["A", "B"])])
    f = vol.ServedSource(Server()).forecasts(daily)
    # one model, asked once per horizon, with the last INPUT_SESSIONS sessions only
    assert seen == [(h, vol.INPUT_SESSIONS) for h in vol.cv.HORIZONS]
    assert set(f["horizon"]) == set(vol.cv.HORIZONS) and set(f["variant"]) == {"har_sector", "ewma"}
    champ = f[f["variant"] == "har_sector"]
    assert set(champ["model_version"]) == {"7"} and (champ["as_of"] == rng[-1]).all() and (f["lag"] == 1).all()
    assert champ.groupby("horizon")["forecast_var"].first().to_dict() == {h: 0.01 * h for h in vol.cv.HORIZONS}
    assert vol.mon.champion_variant(f) == "har_sector"            # what the tab shows as the champion


def test_the_direct_connection_signs_in_with_mlflows_own_login(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the proxy, the identity token comes from MLflow's own gcloud login (just mlflow-login);
    the usual login may be one Cloud Run rejects (an editor plugin's). Before that login exists,
    the usual one is the fallback."""
    import subprocess

    from app.backend import serving

    def offline(*_a, **_k):
        raise serving.requests.ConnectionError("no proxy")

    own = tmp_path / "gcloud-mlflow"
    logged_in = {"own": False}
    calls: list[Path | None] = []

    def fake_gcloud(*args: str, config: Path | None = None) -> str:
        if args[0] == "run":
            return "https://mlflow.example.run.app"
        calls.append(config)
        if config is not None and not logged_in["own"]:
            raise subprocess.CalledProcessError(1, "gcloud", stderr="You do not currently have an active account selected.")
        return "own-token" if config is not None else "usual-token"

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "before")            # restored after the test
    monkeypatch.setattr(serving.requests, "get", offline)
    monkeypatch.setattr(serving, "_gcloud", fake_gcloud)
    monkeypatch.setenv("PM_MLFLOW_GCLOUD", str(own))

    assert serving.Connection().uri() == "https://mlflow.example.run.app"
    assert calls == [own, None] and serving.os.environ["MLFLOW_TRACKING_TOKEN"] == "usual-token"
    logged_in["own"] = True
    calls.clear()
    serving.Connection().uri()
    assert calls == [own] and serving.os.environ["MLFLOW_TRACKING_TOKEN"] == "own-token"
