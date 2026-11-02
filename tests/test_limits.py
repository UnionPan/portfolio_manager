"""Risk limits (core/engine/limits.py) on hand-computed books."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import limits as lm
from core.engine.optimize import book_variance


def test_the_repo_limits_file_loads() -> None:
    limits = lm.load()
    assert set(limits) == set(lm.MEASURES)
    assert (limits["margin_cushion"].warn, limits["margin_cushion"].hard) == (0.30, 0.20)
    assert (limits["gross"].warn, limits["gross"].hard) == (1.3, 1.5)


@pytest.mark.parametrize(("text", "error"), [
    ("[leverage]\nwarn = 1\nhard = 2\n", "unknown limit 'leverage'"),
    ("[gross]\nhard = 2\n", "exactly a warn and a hard level"),
    ("[gross]\nwarn = 2\nhard = 1.5\n", "beyond its hard level"),
    ("[margin_cushion]\nwarn = 0.1\nhard = 0.2\n", "beyond its hard level"),   # a floor warns above it
])
def test_load_rejects_a_bad_file(tmp_path: Path, text: str, error: str) -> None:
    (tmp_path / "limits.toml").write_text(text)
    with pytest.raises(ValueError, match=error):
        lm.load(tmp_path / "limits.toml")


def test_a_limit_left_out_is_off(tmp_path: Path) -> None:
    (tmp_path / "limits.toml").write_text("[gross]\nwarn = 1.3\nhard = 1.5\n")
    checks = lm.check(lm.readings(pd.Series({"A": 2.0}), maintenance={"A": 0.25}), lm.load(tmp_path / "limits.toml"))
    assert [c.name for c in checks] == ["gross"]


def test_margin_cushion_by_hand() -> None:
    """Equity 100: A $150 (25% maintenance), B $50 (50%), so a $100 loan. The positions carry
    0.75 x 150 + 0.5 x 50 = 137.5 above their requirement, and the cushion is 1 - 100/137.5."""
    w = pd.Series({"A": 1.5, "B": 0.5})
    r = lm.margin_cushion(w, {"A": 0.25, "B": 0.50})
    assert r.value == pytest.approx(1 - 100 / 137.5) and r.detail is None
    x = r.value                                         # at that fall, equity equals the requirement
    equity, requirement = 200 * (1 - x) - 100, (0.25 * 150 + 0.5 * 50) * (1 - x)
    assert equity == pytest.approx(requirement)


def test_margin_cushion_matches_a_direct_simulation() -> None:
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(50):
        w = pd.Series(rng.uniform(0.05, 0.6, 6), index=list("ABCDEF"))
        m = dict(zip(w.index, rng.choice([0.25, 0.3, 0.45, 0.5], 6), strict=True))
        x = lm.margin_cushion(w, m).value
        if 0 < x < 1:
            loan = w.sum() - 1
            ratios = pd.Series(m)
            assert w.sum() * (1 - x) - loan == pytest.approx(float((ratios * w).sum()) * (1 - x))
            checked += 1
    assert checked > 25


def test_margin_cushion_edges() -> None:
    assert lm.margin_cushion(pd.Series({"A": 0.8}), {"A": 0.25}).value == 1.0            # no loan
    assert lm.margin_cushion(pd.Series({"A": 1.2, "B": -0.2}), {}).value is None          # a short
    gone = lm.margin_cushion(pd.Series({"A": 3.0}), {"A": 0.75})                          # carries 0.75, owes 2
    assert gone.value == 0.0 and "already" in gone.detail
    unknown = lm.margin_cushion(pd.Series({"A": 1.5, "NEW": 0.1}), {"A": 0.25})
    assert unknown.value == pytest.approx(1 - 0.6 / (0.75 * 1.5)) and "NEW" in unknown.detail


def test_concentration_measures() -> None:
    w = pd.Series({"SNDK": 0.48, "MU": 0.21, "GOOG": 0.25, "X": -0.05})
    themes = {"SNDK": "Memory & Storage", "MU": "Memory & Storage", "GOOG": "Mega-cap Platforms"}
    assert lm.gross(w).value == pytest.approx(0.99)
    assert lm.largest_name(w) == lm.Reading(0.48, "SNDK")
    assert lm.largest_theme(w, themes) == lm.Reading(pytest.approx(0.69), "Memory & Storage")
    assert lm.largest_theme(pd.Series({"X": -0.9}), themes) == lm.Reading(0.9, "Unclassified")


def test_forecast_vol_annualizes_the_reported_variance() -> None:
    sd = np.array([0.05, 0.08, 0.06])                  # over 21 sessions
    corr = np.array([[1, 0.6, 0.2], [0.6, 1, 0.4], [0.2, 0.4, 1]])
    cov = pd.DataFrame(np.outer(sd, sd) * corr, index=list("ABC"), columns=list("ABC"))
    w = pd.Series({"A": 1.0, "B": 0.5, "C": -0.5, "NEW": 0.1})
    r = lm.forecast_vol(w, cov, 21)
    assert r.value == pytest.approx(math.sqrt(book_variance(w, cov) * 12))
    assert "NEW" in r.detail


def test_market_beta_counts_unknown_names_at_one() -> None:
    r = lm.market_beta(pd.Series({"A": 1.5, "B": 0.5}), {"A": 2.0})
    assert r.value == pytest.approx(3.5) and "B" in r.detail


def test_check_statuses_and_room() -> None:
    limits = {"gross": lm.Limit("gross", 1.3, 1.5), "margin_cushion": lm.Limit("margin_cushion", 0.30, 0.20),
              "largest_name": lm.Limit("largest_name", 0.20, 0.25), "drawdown": lm.Limit("drawdown", 0.15, 0.25)}
    readings = {"gross": lm.Reading(2.46), "margin_cushion": lm.Reading(0.25), "largest_name": lm.Reading(0.10, "GOOG")}
    by = {c.name: c for c in lm.check(readings, limits)}
    assert [c.name for c in lm.check(readings, limits)] == ["margin_cushion", "gross", "largest_name", "drawdown"]
    assert (by["gross"].status, by["gross"].room) == ("hard", pytest.approx(-0.96))
    assert (by["margin_cushion"].status, by["margin_cushion"].room) == ("warn", pytest.approx(0.05))
    assert (by["largest_name"].status, by["largest_name"].detail) == ("ok", "GOOG")
    assert (by["drawdown"].status, by["drawdown"].room) == ("unmeasured", None)
    at_hard = lm.check({"gross": lm.Reading(1.5)}, {"gross": limits["gross"]})[0]
    assert at_hard.status == "warn"                    # a value exactly at the hard level is inside it


def test_readings_ignore_cash_and_closed_positions() -> None:
    r = lm.readings(pd.Series({"A": 1.2, "B": 0.0, "CASH": -0.2}), maintenance={"A": 0.25},
                    themes={"A": "T"}, beta={"A": 1.1})
    assert set(r) == {"gross", "largest_name", "margin_cushion", "largest_theme", "market_beta"}
    assert r["gross"].value == pytest.approx(1.2) and r["market_beta"].value == pytest.approx(1.32)
