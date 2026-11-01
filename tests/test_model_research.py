from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.model_research.data import daily_panel, macro_asof, mature_training
from core.model_research.microstructure import book_features, quote_panel, sampled_variance
from core.model_research.models import fit_predict, risk_covariances


def bars(n=90):
    dates = pd.bdate_range("2020-01-01", periods=n)
    frames = []
    for k, symbol in enumerate(["A", "B", "SPY"]):
        close = 100 * np.exp(np.cumsum(np.sin(np.arange(n) + k) * 0.01))
        frames.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "date": dates,
                    "open": close,
                    "close": close,
                    "high": close * 1.01,
                    "low": close / 1.01,
                    "volume": 1000,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def universe():
    return pd.DataFrame(
        {
            "symbol": ["A", "B", "SPY"],
            "sector": ["Tech", "Energy", "Index"],
            "asset_class": ["stock", "stock", "etf"],
        }
    )


def test_daily_targets_have_execution_lag_and_missing_calendar():
    source = bars()
    dates = sorted(source.date.unique())
    source = source[~((source.symbol == "A") & (source.date == dates[50]))]
    panel = daily_panel(source, universe(), 3)
    a = panel[panel.symbol == "A"].set_index("date")
    assert pd.isna(a.loc[dates[47], "target"])
    b = panel[panel.symbol == "B"].set_index("date")
    assert b.loc[dates[40], "label_end"] == dates[44]
    assert b.loc[dates[40], "return_target"] == pytest.approx(
        b.loc[dates[44], "close"] / b.loc[dates[41], "close"] - 1
    )
    assert b.loc[dates[40], "target"] == pytest.approx(b.loc[dates[42:45], "var"].sum())


def test_macro_revisions_do_not_leak_and_publication_controls_availability():
    records = pd.DataFrame(
        {
            "series_id": ["X"] * 3,
            "date": ["2020-01-01"] * 2 + ["2020-01-03"],
            "value": [1.0, 9.0, 2.0],
            "realtime_start": ["2020-01-02", "2020-01-05", "2020-01-04"],
            "realtime_end": ["2020-01-04", "9999-12-31", "9999-12-31"],
        }
    )
    sessions = pd.date_range("2020-01-01", periods=6)
    x = macro_asof(records, sessions).set_index("date")
    assert pd.isna(x.loc[sessions[0], "macro_X"])
    assert x.loc[sessions[2], "macro_X"] == 1
    assert x.loc[sessions[4], "macro_X"] == 2  # latest observation, not latest revision
    assert x.loc[sessions[4], "age_X"] == 2
    altered = records.copy()
    altered.loc[1, "value"] = 999
    pd.testing.assert_frame_equal(
        x.iloc[:4], macro_asof(altered, sessions).set_index("date").iloc[:4]
    )


def test_purge_uses_label_end_strictly():
    panel = daily_panel(bars(), universe(), 3)
    start = pd.Timestamp("2020-03-01")
    train = mature_training(panel, start)
    assert (train.label_end < start).all()
    assert (train.date < start).all()
    assert not train.empty


@pytest.mark.parametrize("kind", ["ridge", "sector_ridge", "boost"])
@pytest.mark.parametrize("task", ["vol", "return"])
def test_models_are_finite_and_fit_preprocessing_only_on_training(kind, task):
    panel = daily_panel(bars(180), universe(), 3).dropna(subset=["target", "var_m"])
    train, test = panel.iloc[:200].copy(), panel.iloc[200:210].copy()
    features = ["log_var_d", "log_var_w", "log_var_m"]
    forecast, fitted = fit_predict(train, test, features, task, kind)
    assert np.isfinite(forecast).all()
    if task == "vol":
        assert (forecast > 0).all()
    assert fitted.predict(test).shape == forecast.shape
    pd.testing.assert_frame_equal(train, panel.iloc[:200])
    hostile = pd.concat([test, test.assign(log_var_d=1e9)])
    expanded, _ = fit_predict(train, hostile, features, task, kind)
    np.testing.assert_allclose(forecast, expanded[: len(test)])


def test_covariance_models_are_positive_definite_and_scaled_in_horizon_units():
    rng = np.random.default_rng(22)
    returns = pd.DataFrame(rng.normal(0, 0.02, (300, 6)), columns=list("ABCDEF"))
    sectors = dict(zip(returns.columns, ["T", "T", "T", "E", "E", "E"], strict=True))
    matrices = risk_covariances(returns, sectors, 3, np.full(6, 0.003))
    assert set(matrices) == {"lw", "sector_factor", "vol_scaled"}
    for matrix in matrices.values():
        np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
        assert np.linalg.eigvalsh(matrix).min() > 0
    np.testing.assert_allclose(np.diag(matrices["vol_scaled"]), 0.003)
    twice = risk_covariances(returns, sectors, 6, np.full(6, 0.006))
    np.testing.assert_allclose(twice["lw"], 2 * matrices["lw"])
    with pytest.raises(ValueError):
        risk_covariances(returns.assign(A=np.nan), sectors, 3, np.full(6, 0.003))


def test_quote_features_use_observed_at_and_reject_crossed_or_stale_prices():
    ts = pd.date_range("2026-09-30 14:00", periods=8, freq="5min", tz="UTC")
    q = pd.DataFrame(
        {
            "symbol": "A",
            "snapshot_ts": ts,
            "observed_at": ts + pd.Timedelta(seconds=40),
            "bid_ts": ts,
            "ask_ts": ts,
            "bid": 100.0,
            "ask": 100.02,
        }
    )
    q.loc[2, "bid"] = 101
    q.loc[3, "bid_ts"] = ts[0] - pd.Timedelta(hours=1)
    out = quote_panel(q)
    assert (out.date.dt.minute % 5 == 0).all()
    assert out.date.min() == ts[0] + pd.Timedelta(minutes=5)
    assert len(out) == 6
    assert "ofi" not in out
    assert out.attrs["rejected"] == 2


def test_order_flow_imbalance_requires_real_sizes_and_matches_book_update():
    with pytest.raises(ValueError, match="size"):
        book_features(pd.DataFrame({"bid": [100.0, 100.0], "ask": [101.0, 101.0]}))
    book = pd.DataFrame(
        {
            "bid": [100.0, 100.0],
            "ask": [101.0, 101.0],
            "bid_size": [10.0, 13.0],
            "ask_size": [20.0, 18.0],
        }
    )
    out = book_features(book)
    assert out.ofi.iloc[1] == 5
    assert out.queue_imbalance.iloc[1] == pytest.approx(-5 / 31)


def test_frequency_variance_does_not_bridge_missing_bins():
    ts = pd.date_range("2026-09-30 13:30", periods=30, freq="min", tz="UTC")
    x = pd.DataFrame(
        {"symbol": "A", "ts": ts, "open": 100.0, "close": 100 * np.exp(np.arange(30) * 0.001)}
    )
    a = sampled_variance(x, 1).iloc[0]
    assert a.n_returns == 30
    b = sampled_variance(x.drop(index=10), 1).iloc[0]
    assert b.n_returns == 28
    assert b.rv < a.rv


def test_research_outputs_are_isolated(tmp_path):
    from core.model_research.study import save_study

    predictions = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=3),
            "symbol": "A",
            "model": "ridge",
            "task": "vol",
            "horizon": 3,
            "target": [1.0, 2.0, 3.0],
            "forecast": [1.0, 2.0, 2.0],
        }
    )
    result = save_study(tmp_path, predictions, {"test": True})
    assert Path(result["predictions"]).is_file()
    assert (tmp_path / "mlflow.db").is_file()
    assert (tmp_path / "manifest.json").is_file()


def test_gamma_boost_preserves_variance_scale():
    panel = daily_panel(bars(180), universe(), 3).dropna(subset=["target", "var_m"])
    panel = panel.assign(target=0.004)
    predicted, _ = fit_predict(panel, panel.iloc[:4], ["log_var_d"], "vol", "boost")
    np.testing.assert_allclose(predicted, 0.004, rtol=1e-5)


def test_frequency_and_quote_pilots_smoke_on_common_targets():
    from core.model_research.pilots import frequency_benchmark, quote_benchmark

    daily = bars(40)
    minutes = []
    for i, date in enumerate(sorted(daily.date.unique())):
        for symbol in ("A", "B"):
            ts = pd.date_range(
                pd.Timestamp(date).tz_localize("America/New_York")
                + pd.Timedelta(hours=9, minutes=30),
                periods=390,
                freq="min",
            )
            prices = 100 * np.exp(np.sin(np.arange(390) + i) * 0.001)
            minutes.append(
                pd.DataFrame({"symbol": symbol, "ts": ts, "open": prices, "close": prices})
            )
    result, diagnostics = frequency_benchmark(pd.concat(minutes), daily, universe())
    assert not result.empty
    assert diagnostics["sessions"] == 40
    assert set(result.horizon) == {1, 3}
    assert result.groupby(["date", "symbol", "horizon"]).target.nunique().max() == 1
    quote_rows = []
    for i, date in enumerate(pd.bdate_range("2026-09-21", periods=6)):
        ts = pd.date_range(
            date.tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30),
            periods=78,
            freq="5min",
        )
        mid = 100 * np.exp(np.sin(np.arange(78) + i) * 0.001)
        quote_rows.append(
            pd.DataFrame(
                {
                    "symbol": "A",
                    "observed_at": ts,
                    "bid_ts": ts,
                    "ask_ts": ts,
                    "bid": mid - 0.01,
                    "ask": mid + 0.01,
                }
            )
        )
    qresult, qinfo = quote_benchmark(pd.concat(quote_rows), universe())
    assert not qresult.empty
    assert qinfo["test_sessions"] == 2


def test_daily_benchmark_forecasts_cannot_see_future_prices():
    from core.model_research.study import daily_benchmark

    source = bars(800)
    start = sorted(source.date.unique())[-35]
    macro = pd.DataFrame(columns=["series_id", "date", "value", "realtime_start", "realtime_end"])
    first, _ = daily_benchmark(source, universe(), macro, horizons=(3,), start=start, step=20)
    cutoff = sorted(source.date.unique())[-15]
    altered = source.copy()
    mask = altered.date >= cutoff
    for column in ["open", "high", "low", "close"]:
        altered.loc[mask, column] *= 2
    second, _ = daily_benchmark(altered, universe(), macro, horizons=(3,), start=start, step=20)
    keys = ["date", "symbol", "task", "horizon", "model"]
    a = first[first.date < cutoff].set_index(keys).forecast.sort_index()
    b = second[second.date < cutoff].set_index(keys).forecast.sort_index()
    pd.testing.assert_series_equal(a, b)


def test_runner_end_to_end_freezes_inputs_tracks_and_reloads_models(tmp_path, monkeypatch):
    import joblib

    from core.model_research.data import FINANCIAL_IDS
    from core.model_research.runner import main

    lake = tmp_path / "lake"
    source = bars(800)
    base = source[source.symbol == "A"]
    copies = [base.assign(symbol=f"S{i}", volume=2000 + i) for i in range(12)]
    daily = pd.concat([source, *copies], ignore_index=True)
    catalog = pd.concat(
        [
            universe(),
            pd.DataFrame(
                {"symbol": [f"S{i}" for i in range(12)], "sector": "Tech", "asset_class": "stock"}
            ),
        ]
    )
    for folder, frame in [("bars_1d", daily), ("universe", catalog)]:
        (lake / folder).mkdir(parents=True)
        frame.to_parquet(lake / folder / f"{folder}.parquet", index=False)
    (lake / "macro_daily").mkdir()
    for series in (*FINANCIAL_IDS, "CPIAUCSL", "PAYEMS"):
        pd.DataFrame(
            {
                "series_id": series,
                "date": daily.date.unique(),
                "value": 10.0,
                "realtime_start": daily.date.unique(),
                "realtime_end": "9999-12-31",
            }
        ).to_parquet(lake / "macro_daily" / f"{series}.parquet", index=False)
    output = tmp_path / "study"
    start = pd.Timestamp(sorted(source.date.unique())[-32]).strftime("%Y-%m-%d")
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--lake", str(lake), "--output", str(output), "--start", start, "--daily-only"],
    )
    main()
    assert (output / "volatility_scores.png").stat().st_size > 1000
    risk = pd.read_csv(output / "covariance_probes.csv")
    assert set(risk.horizon) == {3, 21}
    assert set(risk.model) >= {"lw", "sector_factor", "macro_factor", "har_scaled"}
    fitted = joblib.load(output / "models/vol_H3_ridge_financial.joblib")
    assert fitted.task == "vol"
    assert (output / "sources/core/model_research/models.py").is_file()
    assert (output / "inputs/bars_1d/bars_1d.parquet").is_file()
    from core.model_research.analysis import analyze

    analyze(output)
    assert (output / "covariance_intervals.csv").is_file()
    assert (output / "feature_coefficients.csv").is_file()
    from core.model_research.runner import _pilot_artifacts

    predictions = pd.read_parquet(output / "predictions.parquet")
    tracking = f"sqlite:///{output / 'mlflow.db'}"
    scores = _pilot_artifacts(output, "pilot_smoke", predictions, {"test": True}, tracking)
    assert not scores.empty


def test_covariance_score_is_stable_positive_definite_gaussian_score():
    from core.model_research.study import covariance_score

    matrix = np.diag([1e-6, 2e-6])
    innovation = np.array([0.001, 0.002])
    expected = (np.log(2e-12) + 1 + 2) / 2
    assert covariance_score(matrix, innovation) == pytest.approx(expected)
    with pytest.raises(ValueError, match="positive definite"):
        covariance_score(np.diag([-1.0, 1.0]), innovation)


def test_quote_scoring_counts_sessions_and_floors_zero_persistence():
    from core.model_research.study import score_predictions

    dates = pd.date_range("2026-09-30 14:00", periods=8, freq="5min", tz="UTC")
    rows = pd.DataFrame(
        {
            "date": dates,
            "symbol": "A",
            "model": "persistence",
            "task": "vol",
            "horizon": 3,
            "target": 0.001,
            "forecast": 0.0,
        }
    )
    scores, _, _ = score_predictions(rows)
    assert scores.sessions.iloc[0] == 1
    assert np.isfinite(scores.calibration.iloc[0])


def test_block_intervals_are_reproducible_and_refuse_tiny_samples():
    from core.model_research.analysis import moving_block_interval

    values = np.arange(30.0)
    assert moving_block_interval(values) == moving_block_interval(values)
    low, high = moving_block_interval(values)
    assert low < values.mean() < high
    assert all(np.isnan(v) for v in moving_block_interval([1.0, 2.0]))


def test_daily_forecasts_do_not_require_future_labels_for_eligibility():
    from core.model_research.study import daily_benchmark

    source = bars(800)
    sessions = sorted(source.date.unique())
    source = source[~((source.symbol == "A") & (source.date >= sessions[-15]))]
    macro = pd.DataFrame(columns=["series_id", "date", "value", "realtime_start", "realtime_end"])
    predictions, _ = daily_benchmark(
        source, universe(), macro, horizons=(3,), start=sessions[-35], step=20
    )
    past = predictions[(predictions.symbol == "A") & (predictions.date == sessions[-17])]
    assert past.model.nunique() == 16
    assert past.target.isna().all()
    assert np.isfinite(past.forecast).all()
    latest = predictions[predictions.date == sessions[-1]]
    assert not latest.empty
