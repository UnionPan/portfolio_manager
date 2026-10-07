"""Tests for core.engine.signals (return signals for the engine): point-in-time scores, ICs
and the IC a decision may use. (tests/test_signals.py covers core/signals.py, the agents' market signals.)"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import conventions as cv
from core.engine import signals


def _returns(n: int = 900, k: int = 40, edge: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Daily returns; with edge > 0, each name's drift persists for long stretches, so
    momentum (past 12-1 month return) predicts the next weeks."""
    rng = np.random.default_rng(seed)
    drift = np.repeat(rng.normal(0, 1, (n // 300 + 1, k)), 300, axis=0)[:n] * edge
    r = drift + rng.normal(0, 0.015, (n, k))
    return pd.DataFrame(r, index=pd.bdate_range("2021-01-04", periods=n), columns=[f"S{i}" for i in range(k)])


def test_forward_returns_cover_the_holding_window() -> None:
    tr = _returns(60, 3)
    fwd = signals.forward_returns(tr, 5)
    i = 20
    want = (1 + tr.iloc[i + 1 + cv.LAG: i + 1 + cv.LAG + 5]).prod() - 1
    pd.testing.assert_series_equal(fwd.iloc[i], want, check_names=False)
    assert fwd.iloc[-(5 + cv.LAG):].isna().all().all()             # windows not closed yet


def test_scores_are_point_in_time_and_need_a_year() -> None:
    tr = _returns(400, 5)
    s = signals.panel("momentum", tr)
    assert s.iloc[: signals.MIN_HISTORY - 1].isna().all().all()
    later = tr.copy()
    later.iloc[300:] *= -3                                          # rewrite the future
    pd.testing.assert_frame_equal(s.iloc[:300], signals.panel("momentum", later).iloc[:300])
    assert s.iloc[299].equals(signals.momentum_12_1(tr.iloc[:300]).iloc[-1].where(s.iloc[299].notna()))


def test_usable_ic_sees_only_closed_windows_and_needs_evidence() -> None:
    h = 5
    tr = _returns(edge=0.002)
    ic = signals.ic_series(signals.panel("momentum", tr), tr, h)
    sessions = tr.index
    t = sessions[700]
    used = signals.usable_ic(ic, t, sessions, h)
    summary = signals.ic_summary(ic, h)
    assert summary["ic"] > 0.05 and summary["t"] > 3 and 0 < used < summary["ic"] * 1.5
    # the IC at t uses windows that closed by t: rewriting returns after t changes nothing
    later = tr.copy()
    later.iloc[701:] = -later.iloc[701:]
    ic2 = signals.ic_series(signals.panel("momentum", later), later, h)
    assert signals.usable_ic(ic2, t, sessions, h) == pytest.approx(used)
    # no track record yet, or no edge: zero
    assert signals.usable_ic(ic, sessions[300], sessions, h) == 0.0
    noise = _returns(edge=0.0, seed=1)
    ic0 = signals.ic_series(signals.panel("momentum", noise), noise, h)
    assert signals.usable_ic(ic0, noise.index[850], noise.index, h) < 0.01


def test_hac_t_accounts_for_overlap() -> None:
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0.01, 0.1, 2000)).rolling(10).mean().dropna().to_numpy()  # overlapping
    assert abs(signals.hac_t(x, 15)) < abs(signals.hac_t(x, 0))
