"""Daily live scoring: grade every published forecast once its 3 sessions have passed.

    python -m vol_pipeline.evaluate                    # BigQuery -> gs://<project>-ml/scores + MLflow
    python -m vol_pipeline.evaluate --out ./scores     # write to a local folder instead

For each published forecast (pm_ml.forecasts) whose target window is complete,
computes the realized variance exactly as in training and the QLIKE loss, and
writes one file per forecast session (BigQuery: pm_ml.forecast_scores).
Sessions are written once; the newest few are rewritten each day in case a
bar was corrected.

Then it checks the champion against the EWMA baseline over the last WINDOW
scored sessions (Diebold-Mariano on the same symbols and sessions). If the
champion is significantly worse, it logs a structured "vol_champion_degraded"
warning, which Cloud Monitoring turns into an email. It does not roll back on
its own: move the alias (docs/ml-pipeline.md) after a look at the evidence.
Each run is logged in MLflow experiment "vol-forecast-live".
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa

from vol_pipeline import data, settings, tracking

log = logging.getLogger("vol_pipeline.evaluate")

WINDOW = 20           # sessions in the rolling comparison
MIN_SESSIONS = 10     # fewer than this: too early to judge
DEGRADED_P = 0.10     # one-sided p-value that EWMA beats the champion
REWRITE = 5           # newest scored sessions rewritten every run
DEGRADED_EVENT = "vol_champion_degraded"


@dataclass(frozen=True)
class Health:
    sessions: int                 # scored sessions in the window
    champion: float               # mean QLIKE, champion
    ewma: float                   # mean QLIKE, baseline, same rows
    p_ewma_better: float          # Diebold-Mariano, one-sided
    degraded: bool

    @property
    def ratio(self) -> float:
        return self.champion / self.ewma if self.ewma else float("nan")


def _lag(forecasts: pd.DataFrame) -> pd.Series:
    """Rows published before the lag column existed used lag 0 (sessions t+1 .. t+H)."""
    return forecasts["lag"].fillna(0).astype(int) if "lag" in forecasts else pd.Series(0, index=forecasts.index)


def score(forecasts: pd.DataFrame, daily: pd.DataFrame, events: pd.DataFrame | None = None,
          scored_at: pd.Timestamp | None = None) -> pd.DataFrame:
    """Every published forecast whose window has passed, scored against its own
    horizon and lag, with the realized target and the loss."""
    from core import voleval as ev
    from core import volmodels as vm

    v = vm.daily_variance(daily)
    sessions = np.sort(v["date"].unique())
    reactions = (ev.earnings_reaction_sessions(events, sessions)
                 if events is not None and len(events) else None)
    f = forecasts.assign(lag=_lag(forecasts), horizon=forecasts["horizon"].astype(int))
    parts = []
    for (h, lag), g in f.groupby(["horizon", "lag"]):
        ds = vm.har_features(v, int(h), lag=int(lag))
        targets = ds.dropna(subset=["target"])[["symbol", "date", "target"]]
        m = g.merge(targets, left_on=["symbol", "as_of"], right_on=["symbol", "date"], how="inner")
        m = m.dropna(subset=["forecast_var"]).rename(columns={"target": "target_var"})
        if m.empty:
            continue
        m["qlike"] = ev.qlike_rows(m["target_var"], m["forecast_var"])
        m["earnings_window"] = (ev.earnings_window(m["symbol"], m["as_of"], reactions, sessions, int(h), int(lag))
                                if reactions is not None else False)
        parts.append(m)
    columns = [f.name for f in settings.SCORES_SCHEMA]
    if not parts:
        return pd.DataFrame(columns=columns)
    out = pd.concat(parts, ignore_index=True)
    out["scored_at"] = scored_at or pd.Timestamp.now(tz="UTC")
    return out[columns].sort_values(["as_of", "horizon", "symbol", "variant"]).reset_index(drop=True)


def health(scores: pd.DataFrame, horizon: int) -> Health | None:
    """Champion vs EWMA for one horizon on its last WINDOW scored sessions (same symbols and sessions)."""
    from core import voleval as ev

    scores = scores[scores["horizon"] == horizon] if len(scores) else scores
    if scores.empty:
        return None
    sessions = np.sort(scores["as_of"].unique())[-WINDOW:]
    recent = scores[scores["as_of"].isin(sessions)]
    champ = recent[recent["variant"] != "ewma"]
    base = recent[recent["variant"] == "ewma"]
    both = champ.merge(base, on=["symbol", "as_of", "lag"], suffixes=("", "_ewma"))
    if both.empty:
        return None
    dm = ev.diebold_mariano(both["qlike_ewma"], both["qlike"], both["as_of"], horizon=horizon)
    n = int(both["as_of"].nunique())
    p = dm["p_a_better"] if np.isfinite(dm["p_a_better"]) else float("nan")
    degraded = bool(n >= MIN_SESSIONS and both["qlike"].mean() > both["qlike_ewma"].mean() and p < DEGRADED_P)
    return Health(n, float(both["qlike"].mean()), float(both["qlike_ewma"].mean()), p, degraded)


def _alert(h: Health, champion: str, horizon: int) -> None:
    """One structured line: Cloud Logging reads `severity`, the alert policy matches `event`."""
    print(json.dumps({
        "severity": "WARNING", "event": DEGRADED_EVENT,
        "message": (f"vol champion {champion} (H={horizon}) is worse than EWMA over the last {h.sessions} "
                    f"sessions: QLIKE {h.champion:.3f} vs {h.ewma:.3f} (DM p={h.p_ewma_better:.3f})"),
        "champion": champion, "horizon": horizon, "sessions": h.sessions, "qlike_champion": h.champion,
        "qlike_ewma": h.ewma, "p_ewma_better": h.p_ewma_better,
    }), flush=True)


def run(forecasts: pd.DataFrame, daily: pd.DataFrame, *, events: pd.DataFrame | None = None,
        out: str = settings.SCORES_URI) -> tuple[pd.DataFrame, dict[int, Health]]:
    import mlflow

    scores = score(forecasts, daily, events)
    done = data.existing_sessions(out)
    sessions = sorted({d.date() for d in pd.to_datetime(scores["as_of"])})
    to_write = [s for s in sessions if str(s) not in done] + [s for s in sessions[-REWRITE:] if str(s) in done]
    for s in sorted(set(to_write)):
        part = scores[pd.to_datetime(scores["as_of"]).dt.date == s].assign(
            as_of=lambda d: pd.to_datetime(d["as_of"]).dt.date)
        table = pa.Table.from_pandas(part, schema=settings.SCORES_SCHEMA, preserve_index=False)
        data.write_parquet(table, f"{out.rstrip('/')}/dt={s}/scores.parquet")
    horizons = sorted(int(h) for h in scores["horizon"].unique()) if len(scores) else []
    healths = {h: x for h in horizons if (x := health(scores, h)) is not None}

    mlflow.set_experiment(settings.LIVE_EXPERIMENT)
    latest = sessions[-1] if sessions else None
    with mlflow.start_run(run_name=f"evaluate-{latest or 'nothing-yet'}"):
        mlflow.set_tags(tracking.context_tags() | {"output": out})
        mlflow.log_params({"window": WINDOW, "min_sessions": MIN_SESSIONS, "degraded_p": DEGRADED_P})
        mlflow.log_metrics({"sessions_scored": len(sessions), "sessions_written": len(set(to_write)),
                            "forecasts_scored": len(scores)})
        if latest is not None:
            day = scores[pd.to_datetime(scores["as_of"]).dt.date == latest]
            for (h, variant), g in day.groupby(["horizon", "variant"]):
                mlflow.log_metric(f"h{h}/latest_session/qlike_{variant}", float(g["qlike"].mean()))
            mlflow.set_tag("latest_session", str(latest))
            mlflow.log_text(day.to_csv(index=False, float_format="%.6g"), "latest_session_scores.csv")
        for h, x in healths.items():
            mlflow.log_metrics({f"h{h}/window/sessions": x.sessions, f"h{h}/window/qlike_champion": x.champion,
                                f"h{h}/window/qlike_ewma": x.ewma, f"h{h}/window/ratio": x.ratio})
            if np.isfinite(x.p_ewma_better):
                mlflow.log_metric(f"h{h}/window/p_ewma_better", x.p_ewma_better)
        mlflow.set_tag("degraded", ",".join(f"h{h}" for h, x in healths.items() if x.degraded) or "none")
    if not healths:
        log.info("no forecast has completed its window yet")
    for h, x in healths.items():
        log.info("h%d: %d sessions in window: champion QLIKE %.3f vs EWMA %.3f, DM p(EWMA better)=%s",
                 h, x.sessions, x.champion, x.ewma,
                 f"{x.p_ewma_better:.3f}" if np.isfinite(x.p_ewma_better) else "n/a")
        if x.degraded:
            champion = next((v for v in scores.loc[scores["horizon"] == h, "variant"].unique() if v != "ewma"), "?")
            _alert(x, champion, h)
    return scores, healths


def main(argv: list[str] | None = None) -> None:
    from core import bq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=settings.SCORES_URI)
    ap.add_argument("--data-as-of", default=None,
                    help="read the data as it was at this UTC time (a past run's data.read_at tag)")
    ap.add_argument("--data-end", default=None, help="the last bar date to read (a past run's data.end tag)")
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    forecasts = bq.forecasts()
    if forecasts.empty:
        log.info("no published forecasts yet")
        return
    start = pd.Timestamp(forecasts["as_of"].min()) - pd.Timedelta(days=60)   # features need a month first
    daily = data.daily_bars(start=start.date(), source="bigquery", as_of=args.data_as_of, end=args.data_end)
    tracking.record_data(daily)
    try:
        events = data.earnings_events(source="bigquery", as_of=args.data_as_of)
        tracking.record_data(events)
    except Exception as exc:
        log.warning("no earnings calendar (%s); earnings_window left false", exc)
        events = None
    run(forecasts, daily, events=events, out=args.out)


if __name__ == "__main__":
    main()
