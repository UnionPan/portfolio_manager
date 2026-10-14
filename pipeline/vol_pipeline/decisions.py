"""Do the engine's return models earn their keep? Weekly decision backtests in MLflow.

    python -m vol_pipeline.decisions                    # H = 3, 5, 10, 21 -> MLflow "decision-backtest"
    python -m vol_pipeline.decisions --horizons 5

For each horizon, every policy in core.engine.decisions.default_grid (equal
weight, inverse vol, minimum variance, momentum long-only and long/short at two
risk aversions, reversal long/short) is rebalanced every H sessions since
EVAL_START, net of spreads and borrow. One child run per policy carries its
summary and net asset value; the parent logs the comparisons in COMPARISONS and
tags `evidence` with those significant at p < EVIDENCE_P. Nothing is promoted
automatically: defaults change by hand, after a look at the evidence and the
caveats in docs/portfolio-engine.md, section 10.
"""

from __future__ import annotations

import argparse
import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from core import conventions as cv
from core.engine import decisions as dec
from vol_pipeline import settings, tracking

if TYPE_CHECKING:
    from core.engine import Engine

log = logging.getLogger("vol_pipeline.decisions")

EVIDENCE_P = 0.05
# (policy, what it must beat): a return model against the same risk model and limits without it,
# or "cash" for market-neutral books (is the return over cash distinguishable from zero?)
COMPARISONS = (
    ("momentum_long_only", "min_variance"),
    ("momentum_long_only", "equal_weight"),
    ("min_variance", "equal_weight"),
    ("inverse_vol", "equal_weight"),
    ("momentum_long_short", "cash"),
    ("momentum_long_short_g2", "cash"),
    ("reversal_long_short", "cash"),
)


def _p_from_t(t: float) -> float:
    return float(0.5 * math.erfc(t / math.sqrt(2))) if np.isfinite(t) else float("nan")


def run(engine: Engine, *, horizons: list[int] | None = None, start: str = settings.EVAL_START,
        top_n: int | None = 60) -> dict[int, dict[str, dec.DecisionBacktest]]:
    import mlflow

    horizons = horizons or [h for h in cv.HORIZONS if h > 1]
    mlflow.set_experiment(settings.DECISION_EXPERIMENT)
    results: dict[int, dict[str, dec.DecisionBacktest]] = {}
    evidence, table = [], []
    with mlflow.start_run(run_name=f"decisions-{engine.market.session().date()}"):
        mlflow.set_tags(tracking.context_tags())
        mlflow.log_params({"start": start, "horizons": ",".join(map(str, horizons)), "top_n": top_n,
                           "evidence_p": EVIDENCE_P})
        for h in horizons:
            grid = dec.default_grid(h, top_n)
            results[h] = {}
            for name, (spec, baseline) in grid.items():
                res = dec.decision_backtest(engine, spec, baseline=baseline, start=start, name=name)
                results[h][name] = res
                s = res.summary()
                with mlflow.start_run(run_name=f"h{h}-{name}", nested=True):
                    mlflow.log_params({"horizon": h, "policy": name, "baseline": baseline or "optimizer",
                                       "return_model": spec.return_model, "constraints": repr(spec.constraints),
                                       "gamma": spec.gamma, "vol_model": spec.vol_model, "corr_model": spec.corr_model})
                    mlflow.log_metrics({k: v for k, v in s.items() if np.isfinite(v)})
                    mlflow.log_text(res.nav().to_csv(float_format="%.6g"), "nav.csv")
                mlflow.log_metrics({f"h{h}/{name}/{k}": v for k, v in s.items()
                                    if k in ("sharpe", "ann_return", "ann_vol", "cost_ann") and np.isfinite(v)})
            for a, b in COMPARISONS:
                if b == "cash":
                    s = results[h][a].summary()
                    row = {"horizon": h, "policy": a, "versus": b, "diff_ann": s["ann_return"],
                           "t": s["t_excess"], "p_a_better": _p_from_t(s["t_excess"])}
                else:
                    row = {"horizon": h, "policy": a, "versus": b, **dec.compare(results[h][a], results[h][b])}
                table.append(row)
                if row["p_a_better"] < EVIDENCE_P:
                    evidence.append(f"h{h}:{a}>{b}")
            log.info("h%d: %s", h, ", ".join(f"{n} Sharpe {r.summary()['sharpe']:.2f}" for n, r in results[h].items()))
        mlflow.log_text(pd.DataFrame(table).to_csv(index=False, float_format="%.4g"), "comparisons.csv")
        mlflow.set_tag("evidence", ",".join(evidence) or "none")
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizons", type=int, nargs="+", default=None)
    ap.add_argument("--start", default=settings.EVAL_START)
    ap.add_argument("--data-as-of", default=None,
                    help="read the data as it was at this UTC time (a past run's data.read_at tag)")
    ap.add_argument("--data-end", default=None, help="the last bar date to read (a past run's data.end tag)")
    args = ap.parse_args(argv)

    tracking.setup_logging()
    tracking.load_dotenv()
    tracking.connect()
    from core.engine import Engine

    engine = Engine.from_bigquery(data_as_of=args.data_as_of, data_end=args.data_end)
    tracking.record_data(engine.market.data_versions)
    run(engine, horizons=args.horizons, start=args.start)


if __name__ == "__main__":
    main()
