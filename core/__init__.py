"""Quant core: data, portfolio state, risk, optimization, backtesting.

This package is intentionally agent-free and UI-free. Every public function
should be unit-testable in isolation. Agents in `agents/` import from here;
the Streamlit app in `app/` imports from here; notebooks import from here.
"""
