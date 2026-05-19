"""On-disk parquet cache for data-layer functions.

We cache aggressively because free APIs rate-limit, and the same query gets
re-run constantly during interactive work. Cache keys are deterministic hashes
of (function name, sorted kwargs). TTL is per-call, with a sensible default.

Use as a decorator:

    @parquet_cache(ttl=timedelta(hours=1))
    def get_prices(tickers, start, end):
        ...

The wrapped function must return a pandas DataFrame or Series.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import pandas as pd
from loguru import logger

P = ParamSpec("P")
R = TypeVar("R", pd.DataFrame, pd.Series)

# Cache lives under <project_root>/data/cache/. Resolved relative to this file
# so it works regardless of cwd (notebooks, scripts, tests).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = _PROJECT_ROOT / "data" / "cache"


def _make_key(func_name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Stable hash of a call's identity, used as the cache filename stem."""
    payload = {
        "fn": func_name,
        "args": [_serialize(a) for a in args],
        "kwargs": {k: _serialize(v) for k, v in sorted(kwargs.items())},
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{func_name}__{digest}"


def _serialize(v: Any) -> Any:
    """Render values into something json.dumps can handle deterministically."""
    if isinstance(v, list | tuple):
        return [_serialize(x) for x in v]
    if hasattr(v, "isoformat"):  # date / datetime
        return v.isoformat()
    return v


def parquet_cache(
    ttl: timedelta = timedelta(hours=1),
    subdir: str = "",
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator: cache a DataFrame/Series-returning function to parquet.

    Parameters
    ----------
    ttl : timedelta
        How long a cache file is considered fresh. After this, we refetch.
    subdir : str
        Optional subfolder under data/cache/ for organization (e.g. "prices",
        "fundamentals"). Created on demand.
    """

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            force = kwargs.pop("force_refresh", False)
            cache_subdir = CACHE_DIR / subdir if subdir else CACHE_DIR
            cache_subdir.mkdir(parents=True, exist_ok=True)
            key = _make_key(func.__name__, args, kwargs)
            path = cache_subdir / f"{key}.parquet"

            if not force and path.exists():
                age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
                if age < ttl:
                    logger.debug(f"cache hit: {func.__name__} (age={age})")
                    df = pd.read_parquet(path)
                    # Series round-tripped through parquet becomes a 1-col DataFrame.
                    # Restore Series if that's what the caller expects.
                    if df.shape[1] == 1 and df.columns[0] == "__series__":
                        return df["__series__"].rename(None)  # type: ignore[return-value]
                    return df  # type: ignore[return-value]
                logger.debug(f"cache stale: {func.__name__} (age={age} > ttl={ttl})")

            logger.info(f"fetching: {func.__name__}({args}, {kwargs})")
            result = func(*args, **kwargs)

            # Persist
            to_save = result.to_frame("__series__") if isinstance(result, pd.Series) else result
            to_save.to_parquet(path)
            return result

        return wrapper

    return decorator


def clear_cache(subdir: str = "") -> int:
    """Delete all cached parquets (or a subfolder's worth). Returns count deleted."""
    target = CACHE_DIR / subdir if subdir else CACHE_DIR
    if not target.exists():
        return 0
    files = list(target.rglob("*.parquet"))
    for f in files:
        f.unlink()
    logger.info(f"cleared {len(files)} cache files from {target}")
    return len(files)
