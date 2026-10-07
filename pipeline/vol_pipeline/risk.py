"""Is the engine's risk number right? Daily live scoring and the weekly model comparison.

    python -m vol_pipeline.risk score       # BigQuery -> gs://<project>-ml/risk_scores + MLflow "risk-model-live"
    python -m vol_pipeline.risk backtest    # every risk model and horizon since 2020 -> MLflow "risk-model"
    python -m vol_pipeline.risk score --out ./risk_scores     # write to a local folder instead

score: for every decision session since BACKFILL_START whose holding window has
ended, builds the reference books (core.engine.backtest) with the engine's
default risk model, HAR (shrunk) vols x QIS correlations, and records the
model's variance, the flat-correlation check, the reported variance (the
larger) and the realized simple total return, per horizon (BigQuery:
pm_ml.risk_scores). Each session and horizon is written once; the newest
REWRITE sessions are rewritten in case a bar was corrected.

Then, per horizon, over the last WINDOW scored sessions: realized over reported
variance for the discretionary-style books, with a 90% block-bootstrap
interval. If the whole interval lies above HIGH (risk understated) or below
LOW (overstated), it logs a structured "risk_model_miscalibrated" warning,
which Cloud Monitoring emails. Nothing changes on its own.

backtest: core.engine.backtest.risk_backtest for every candidate and horizon,
logged to MLflow: bias and realized risk per portfolio type, and whether any
candidate builds significantly lower-risk minimum-variance books than the default.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from core import conventions as cv
from core.engine import backtest as bt
from vol_pipeline import data, settings, tracking

if TYPE_CHECKING:
    from core.engine import Engine

log = logging.getLogger("vol_pipeline.risk")

LIVE = next(c for c in bt.CANDIDATES if c.name == "har_qis")   # PortfolioSpec's default vol and corr models
BACKFILL_START = "2025-01-02"
WINDOW = 126            # sessions in the calibration check (about half a year)
MIN_SESSIONS = 40       # fewer than this: too early to judge
HIGH, LOW = 1.5, 1 / 1.5
WATCH = "book"          # the reference books that look like the real one
REWRITE = 5
CHALLENGER_P = 0.05     # a candidate whose minimum-variance books are riskier than the default's with this confidence
MISCALIBRATED_EVENT = "risk_model_miscalibrated"


@dataclass(frozen=True)
class Calibration:
    horizon: int
    portfolio: str
    sessions: int
    bias: float          # mean realized R² / mean reported variance
    lo: float            # 90% interval
    hi: float
    bias_model: float    # against the model's own variance (no flat-correlation check)

    @property
    def verdict(self) -> str:
        if self.sessions < MIN_SESSIONS or not np.isfinite(self.lo):
            return "too early"
        return "understated" if self.lo > HIGH else "overstated" if self.hi < LOW else "ok"


# ---------------------------------------------------------------------- #
# Live scoring
# ---------------------------------------------------------------------- #


def pending(engine: Engine, done: set[tuple[str, int]], horizons: list[int],
            start: str = BACKFILL_START) -> dict[int, list[pd.Timestamp]]:
    """Per horizon: sessions whose window has ended and that are not scored yet, plus the newest REWRITE."""
    sessions = engine.market.sessions
    lo = int(np.searchsorted(sessions, np.datetime64(pd.Timestamp(start))))
    out = {}
    for h in horizons:
        complete = [pd.Timestamp(s) for s in sessions[lo: len(sessions) - h - cv.LAG]]
        new = [t for t in complete if (str(t.date()), h) not in done]
        out[h] = sorted(set(new) | set(complete[-REWRITE:]))
    return out


def score(engine: Engine, todo: dict[int, list[pd.Timestamp]], candidate: bt.RiskCandidate = LIVE,
          scored_at: pd.Timestamp | None = None) -> pd.DataFrame:
    columns = [f.name for f in settings.RISK_SCORES_SCHEMA]
    parts = []
    for h, dates in todo.items():
        rows = [r for t in dates for r in bt.score_session(engine, t, (candidate,), horizon=h)]
        if rows:
            parts.append(pd.DataFrame(rows, columns=bt.ROW_COLUMNS).assign(horizon=h))
    if not parts:
        return pd.DataFrame(columns=columns)
    out = pd.concat(parts, ignore_index=True).rename(columns={"t": "as_of"})
    out = out.assign(lag=cv.LAG, vol_model=candidate.vol_model, corr_model=candidate.corr_model,
                     reported=np.maximum(out["predicted"], out["flat"]),
                     scored_at=scored_at or pd.Timestamp.now(tz="UTC"))
    return out[columns].sort_values(["horizon", "as_of", "portfolio", "k"]).reset_index(drop=True)


def write(scores: pd.DataFrame, out: str) -> int:
    """One file per decision session and horizon: dt=<as_of>/h<H>.parquet."""
    n = 0
    for (as_of, h), part in scores.groupby([pd.to_datetime(scores["as_of"]).dt.date, "horizon"]):
        part = part.assign(as_of=as_of)
        table = pa.Table.from_pandas(part, schema=settings.RISK_SCORES_SCHEMA, preserve_index=False)
        data.write_parquet(table, f"{out.rstrip('/')}/dt={as_of}/h{h}.parquet")
        n += 1
    return n


def written(out: str) -> set[tuple[str, int]]:
    """(session, horizon) pairs already scored."""
    pairs = set()
    for name in data.existing_files(out):
        folder, _, file = name.rpartition("/")
        if folder.startswith("dt=") and file.startswith("h") and file.endswith(".parquet"):
            pairs.add((folder.removeprefix("dt="), int(file[1:-len(".parquet")])))
    return pairs


def history(out: str, since: pd.Timestamp) -> pd.DataFrame:
    """Everything scored since `since`: from BigQuery for the bucket, else the local folder."""
    if out.rstrip("/") == settings.RISK_SCORES_URI:
        from core import bq

        return bq.risk_scores(start=since.date())
    files = [p for p in Path(out).glob("dt=*/h*.parquet") if p.parent.name.removeprefix("dt=") >= str(since.date())]
    if not files:
        return pd.DataFrame(columns=[f.name for f in settings.RISK_SCORES_SCHEMA])
    df = pd.concat([pq.read_table(p).to_pandas() for p in files], ignore_index=True)
    return df.assign(as_of=pd.to_datetime(df["as_of"]))


def calibration(scores: pd.DataFrame, horizon: int, portfolio: str = WATCH) -> Calibration | None:
    """Reported risk against realized over the last WINDOW scored sessions."""
    s = scores[(scores["horizon"] == horizon) & (scores["portfolio"] == portfolio)]
    if s.empty:
        return None
    sessions = np.sort(s["as_of"].unique())[-WINDOW:]
    recent = s[s["as_of"].isin(sessions)].rename(columns={"as_of": "t"})
    r2 = recent["realized"] ** 2
    # windows overlap by H - 1 sessions, so resample blocks of at least 2H sessions
    lo, hi = bt.bias_interval(recent, "reported", block=max(10, 2 * horizon))
    return Calibration(horizon, portfolio, len(sessions), float(r2.mean() / recent["reported"].mean()),
                       lo, hi, float(r2.mean() / recent["predicted"].mean()))


def _alert(c: Calibration) -> None:
    """One structured line: Cloud Logging reads `severity`, the alert policy matches `event`."""
    print(json.dumps({
        "severity": "WARNING", "event": MISCALIBRATED_EVENT,
        "message": (f"the engine's reported risk is {c.verdict} at H={c.horizon}: over the last {c.sessions} "
                    f"sessions, realized variance of {c.portfolio} books was {c.bias:.2f}x reported "
                    f"(90% interval {c.lo:.2f}..{c.hi:.2f})"),
        "horizon": c.horizon, "portfolio": c.portfolio, "sessions": c.sessions, "bias": c.bias,
        "bias_lo": c.lo, "bias_hi": c.hi, "verdict": c.verdict,
    }), flush=True)


def run_score(engine: Engine, *, out: str = settings.RISK_SCORES_URI, horizons: list[int] | None = None,
              start: str = BACKFILL_START, candidate: bt.RiskCandidate = LIVE,
              ) -> tuple[pd.DataFrame, dict[int, dict[str, Calibration]]]:
    import mlflow

    horizons = horizons or list(cv.HORIZONS)
    todo = pending(engine, written(out), horizons, start)
    scores = score(engine, todo, candidate)
    files = write(scores, out)
    since = pd.Timestamp(engine.market.sessions[max(0, len(engine.market.sessions) - WINDOW - max(horizons) - 10)])
    hist = history(out, since)
    checks = {h: {p: c for p in bt.PORTFOLIOS if (c := calibration(hist, h, p)) is not None} for h in horizons}
    flagged = {h: c[WATCH] for h, c in checks.items() if WATCH in c and c[WATCH].verdict in ("understated", "overstated")}

    mlflow.set_experiment(settings.RISK_LIVE_EXPERIMENT)
    latest = max((d for ds in todo.values() for d in ds), default=None)
    with mlflow.start_run(run_name=f"risk-score-{latest.date() if latest is not None else 'nothing-yet'}"):
        mlflow.set_tags(tracking.context_tags() | {"output": out, "risk_model": candidate.name})
        mlflow.log_params({"window": WINDOW, "min_sessions": MIN_SESSIONS, "high": HIGH, "low": round(LOW, 4),
                           "watch": WATCH, "vol_model": candidate.vol_model, "corr_model": candidate.corr_model})
        mlflow.log_metrics({"files_written": files, "rows_scored": len(scores)})
        table = []
        for h, by_type in checks.items():
            for p, c in by_type.items():
                mlflow.log_metrics({f"h{h}/{p}/sessions": c.sessions, f"h{h}/{p}/bias": c.bias,
                                    f"h{h}/{p}/bias_model": c.bias_model})
                if np.isfinite(c.lo):
                    mlflow.log_metrics({f"h{h}/{p}/bias_lo": c.lo, f"h{h}/{p}/bias_hi": c.hi})
                table.append(c.__dict__ | {"verdict": c.verdict})
        if table:
            mlflow.log_text(pd.DataFrame(table).to_csv(index=False, float_format="%.4g"), "calibration.csv")
        mlflow.set_tag("miscalibrated", ",".join(f"h{h}:{c.verdict}" for h, c in flagged.items()) or "none")
    for h, by_type in checks.items():
        if (c := by_type.get(WATCH)) is not None:
            log.info("h%d: %d sessions, %s books realized/reported variance %.2f (90%% %.2f..%.2f, model alone %.2f): %s",
                     h, c.sessions, WATCH, c.bias, c.lo, c.hi, c.bias_model, c.verdict)
    for c in flagged.values():
        _alert(c)
    return scores, checks


# ---------------------------------------------------------------------- #
# Weekly comparison of risk models
# ---------------------------------------------------------------------- #


def run_backtest(engine: Engine, *, horizons: list[int] | None = None, start: str = settings.EVAL_START,
                 candidates: tuple[bt.RiskCandidate, ...] = bt.CANDIDATES) -> dict[int, bt.RiskBacktest]:
    import mlflow

    horizons = horizons or list(cv.HORIZONS)
    if LIVE not in candidates:
        raise ValueError(f"the default risk model {LIVE.name} must be among the candidates")
    mlflow.set_experiment(settings.RISK_EXPERIMENT)
    results = {}
    with mlflow.start_run(run_name=f"risk-backtest-{engine.market.session().date()}"):
        mlflow.set_tags(tracking.context_tags() | {"default": LIVE.name})
        mlflow.log_params({"start": start, "horizons": ",".join(map(str, horizons)), "books": bt.N_BOOKS,
                           "candidates": ",".join(f"{c.name}={c.vol_model}x{c.corr_model}" for c in candidates)})
        challengers = []
        for h in horizons:
            res = bt.risk_backtest(engine, candidates, horizon=h, start=start)
            results[h] = res
            summary = res.summary()
            for (p, c), row in summary.iterrows():
                mlflow.log_metrics({f"h{h}/{p}/{c}/{k}": float(row[k]) for k in
                                    ("bias", "bias_model", "realized_vol", "predicted_vol", "coverage")
                                    if np.isfinite(row[k])})
            mlflow.log_text(summary.reset_index().to_csv(index=False, float_format="%.4g"), f"h{h}/summary.csv")
            tests = []
            for c in candidates:
                if c.name == LIVE.name:
                    continue
                for p in ("gmv_long_only", "gmv_long_short"):
                    dm = res.compare(c.name, LIVE.name, p)
                    tests.append({"candidate": c.name, "portfolio": p, **dm})
                    if np.isfinite(dm["p_a_better"]):
                        mlflow.log_metric(f"h{h}/{p}/{c.name}/p_lower_risk_than_default", dm["p_a_better"])
                    if dm["p_a_better"] < CHALLENGER_P:
                        challengers.append(f"h{h}:{p}:{c.name}")
            mlflow.log_text(pd.DataFrame(tests).to_csv(index=False, float_format="%.4g"), f"h{h}/comparisons.csv")
            mlflow.log_metric(f"h{h}/dates", res.rows["t"].nunique())
            log.info("h%d: %d dates scored", h, res.rows["t"].nunique())
        mlflow.set_tag("challengers", ",".join(challengers) or "none")
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["score", "backtest"])
    ap.add_argument("--out", default=settings.RISK_SCORES_URI, help="score: where the files go")
    ap.add_argument("--horizons", type=int, nargs="+", default=list(cv.HORIZONS))
    ap.add_argument("--start", default=None, help=f"score: {BACKFILL_START}; backtest: {settings.EVAL_START}")
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    from core.engine import Engine

    engine = Engine.from_bigquery()
    log.info("market data: %d symbols, sessions %s..%s", engine.market.total_returns.shape[1],
             engine.market.session(engine.market.sessions[0]).date(), engine.market.session().date())
    if args.mode == "score":
        run_score(engine, out=args.out, horizons=args.horizons, start=args.start or BACKFILL_START)
    else:
        run_backtest(engine, horizons=args.horizons, start=args.start or settings.EVAL_START)


if __name__ == "__main__":
    main()
