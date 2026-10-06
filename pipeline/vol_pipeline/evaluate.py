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


def score(forecasts: pd.DataFrame, daily: pd.DataFrame, events: pd.DataFrame | None = None,
          scored_at: pd.Timestamp | None = None) -> pd.DataFrame:
    """Every published forecast whose horizon has passed, with its realized target and loss."""
    from core import voleval as ev
    from core import volmodels as vm

    ds = vm.har_features(vm.daily_variance(daily), settings.HORIZON)
    targets = ds.dropna(subset=["target"])[["symbol", "date", "target"]]
    m = forecasts.merge(targets, left_on=["symbol", "as_of"], right_on=["symbol", "date"], how="inner")
    m = m.dropna(subset=["forecast_var"]).rename(columns={"target": "target_var"})
    m["qlike"] = ev.qlike_rows(m["target_var"], m["forecast_var"])
    if events is not None and len(events) and len(m):
        sessions = np.sort(ds["date"].unique())
        reactions = ev.earnings_reaction_sessions(events, sessions)
        m["earnings_window"] = ev.earnings_window(m["symbol"], m["as_of"], reactions, sessions, settings.HORIZON)
    else:
        m["earnings_window"] = False
    m["scored_at"] = scored_at or pd.Timestamp.now(tz="UTC")
    return m[[f.name for f in settings.SCORES_SCHEMA]].sort_values(["as_of", "symbol", "variant"])


def health(scores: pd.DataFrame) -> Health | None:
    """Champion vs EWMA on the last WINDOW scored sessions (same symbols and sessions)."""
    from core import voleval as ev

    if scores.empty:
        return None
    sessions = np.sort(scores["as_of"].unique())[-WINDOW:]
    recent = scores[scores["as_of"].isin(sessions)]
    champ = recent[recent["variant"] != "ewma"]
    base = recent[recent["variant"] == "ewma"]
    both = champ.merge(base, on=["symbol", "as_of"], suffixes=("", "_ewma"))
    if both.empty:
        return None
    dm = ev.diebold_mariano(both["qlike_ewma"], both["qlike"], both["as_of"], horizon=settings.HORIZON)
    n = int(both["as_of"].nunique())
    p = dm["p_a_better"] if np.isfinite(dm["p_a_better"]) else float("nan")
    degraded = bool(n >= MIN_SESSIONS and both["qlike"].mean() > both["qlike_ewma"].mean() and p < DEGRADED_P)
    return Health(n, float(both["qlike"].mean()), float(both["qlike_ewma"].mean()), p, degraded)


def _alert(h: Health, champion: str) -> None:
    """One structured line: Cloud Logging reads `severity`, the alert policy matches `event`."""
    print(json.dumps({
        "severity": "WARNING", "event": DEGRADED_EVENT,
        "message": (f"vol champion {champion} is worse than EWMA over the last {h.sessions} sessions: "
                    f"QLIKE {h.champion:.3f} vs {h.ewma:.3f} (DM p={h.p_ewma_better:.3f})"),
        "champion": champion, "sessions": h.sessions, "qlike_champion": h.champion, "qlike_ewma": h.ewma,
        "p_ewma_better": h.p_ewma_better,
    }), flush=True)


def run(forecasts: pd.DataFrame, daily: pd.DataFrame, *, events: pd.DataFrame | None = None,
        out: str = settings.SCORES_URI) -> tuple[pd.DataFrame, Health | None]:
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
    h = health(scores)
    champion = next((v for v in scores["variant"].unique() if v != "ewma"), None) if len(scores) else None

    mlflow.set_experiment(settings.LIVE_EXPERIMENT)
    latest = sessions[-1] if sessions else None
    with mlflow.start_run(run_name=f"evaluate-{latest or 'nothing-yet'}"):
        mlflow.set_tags(tracking.context_tags() | {"output": out, "champion_variant": champion or "none"})
        mlflow.log_params({"window": WINDOW, "min_sessions": MIN_SESSIONS, "degraded_p": DEGRADED_P,
                           "horizon": settings.HORIZON})
        mlflow.log_metrics({"sessions_scored": len(sessions), "sessions_written": len(set(to_write)),
                            "forecasts_scored": len(scores)})
        if latest is not None:
            day = scores[pd.to_datetime(scores["as_of"]).dt.date == latest]
            for variant, g in day.groupby("variant"):
                mlflow.log_metric(f"latest_session/qlike_{variant}", float(g["qlike"].mean()))
            mlflow.set_tag("latest_session", str(latest))
            mlflow.log_text(day.to_csv(index=False, float_format="%.6g"), "latest_session_scores.csv")
        if h is not None:
            mlflow.log_metrics({"window/sessions": h.sessions, "window/qlike_champion": h.champion,
                                "window/qlike_ewma": h.ewma, "window/ratio": h.ratio})
            if np.isfinite(h.p_ewma_better):
                mlflow.log_metric("window/p_ewma_better", h.p_ewma_better)
            mlflow.set_tag("degraded", str(h.degraded).lower())
    if h is None:
        log.info("no forecast has completed its %d-session window yet", settings.HORIZON)
    else:
        log.info("%d sessions scored (latest %s); last %d: champion QLIKE %.3f vs EWMA %.3f, DM p(EWMA better)=%s",
                 len(sessions), latest, h.sessions, h.champion, h.ewma,
                 f"{h.p_ewma_better:.3f}" if np.isfinite(h.p_ewma_better) else "n/a")
        if h.degraded:
            _alert(h, champion or "?")
    return scores, h


def main(argv: list[str] | None = None) -> None:
    from core import bq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=settings.SCORES_URI)
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    forecasts = bq.forecasts()
    if forecasts.empty:
        log.info("no published forecasts yet")
        return
    start = pd.Timestamp(forecasts["as_of"].min()) - pd.Timedelta(days=60)   # features need a month first
    daily = data.daily_bars(start=start.date(), source="bigquery")
    try:
        events = data.earnings_events(source="bigquery")
    except Exception as exc:
        log.warning("no earnings calendar (%s); earnings_window left false", exc)
        events = None
    run(forecasts, daily, events=events, out=args.out)


if __name__ == "__main__":
    main()
