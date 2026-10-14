"""Plain HTTP for the public-data collectors (Yahoo, SEC, FINRA).

    body = fetch(url, headers=HEADERS)                      # GET, retried
    rows = json.loads(fetch(url, method="POST", body=b"...", headers=HEADERS))

Throttling (429), server errors and dropped connections are retried with
exponential backoff; any other status fails at once with HttpError.
"""

from __future__ import annotations

import time

from pm_pipeline.robinhood import TRANSIENT_ERRORS, Transport, urllib_transport

RETRIES = 3
RETRY_STATUSES = (429, 500, 502, 503, 504)
_sleep = time.sleep  # tests replace this


class HttpError(RuntimeError):
    def __init__(self, url: str, status: int, body: bytes) -> None:
        super().__init__(f"HTTP {status} from {url.split('?')[0]}: {body[:160]!r}")
        self.status = status


def pause(seconds: float) -> None:
    """Wait between requests to a rate-limited source."""
    _sleep(seconds)


def fetch(url: str, *, method: str = "GET", headers: dict[str, str] | None = None, body: bytes | None = None,
          transport: Transport = urllib_transport, retries: int = RETRIES, backoff: float = 2.0) -> bytes:
    """The response body of a success (2xx; empty for 204 No Content); HttpError otherwise,
    after retries for transient failures."""
    status, raw = 0, b""
    for attempt in range(retries + 1):
        try:
            status, _, raw = transport(method, url, headers or {}, body)
        except TRANSIENT_ERRORS as e:
            status, raw = 0, repr(e).encode()
        if 200 <= status < 300:
            return raw
        if status not in (*RETRY_STATUSES, 0):
            break
        if attempt < retries:
            _sleep(backoff * 2 ** attempt)
    raise HttpError(url, status, raw)
