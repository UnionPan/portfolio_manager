"""Robinhood's official MCP server, spoken over plain HTTP.

Two pieces:

- OAuth session state (`TokenState`) persisted as one SecureString parameter in
  SSM (`TokenStore`). Robinhood *rotates* the refresh token on every refresh,
  so only one writer may refresh: the token-keeper job. Collectors only read.
- `McpClient`: JSON-RPC over MCP streamable HTTP (initialize, tools/call).
  Responses may come back as JSON or as a server-sent-event stream.

Standard library only, so the same module runs in Lambda and locally, and the
HTTP transport is injectable for offline tests.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

RESOURCE = "https://agent.robinhood.com/mcp/trading"
AUTH_METADATA_URL = "https://agent.robinhood.com/.well-known/oauth-authorization-server"
PROTOCOL_VERSION = "2025-06-18"
CLIENT_NAME = "portfolio-manager data pipeline"

# (status, headers with lower-cased keys, body)
Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, dict[str, str], bytes]]


class RobinhoodError(RuntimeError):
    """Any failure talking to Robinhood."""


class RobinhoodAuthError(RobinhoodError):
    """The session is invalid or expired: a browser login is needed."""


class RobinhoodToolError(RobinhoodError):
    """A tool call returned an error result."""


# Network failures worth retrying (a stalled read, a dropped connection).
TRANSIENT_ERRORS = (TimeoutError, ConnectionError, urllib.error.URLError, http.client.HTTPException)


def urllib_transport(
    method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float = 20.0
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


# ---------------------------------------------------------------------- #
# OAuth session state
# ---------------------------------------------------------------------- #


def jwt_expiry(token: str) -> float | None:
    """The `exp` claim of a JWT access token, or None if it isn't a JWT."""
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        payload = parts[1] + "=" * (-len(parts[1]) % 4)
        return float(json.loads(base64.urlsafe_b64decode(payload))["exp"])
    except (ValueError, KeyError):
        return None


@dataclass
class TokenState:
    """Everything needed to call the MCP server and to renew the session."""

    client_id: str
    token_endpoint: str
    tokens: dict[str, Any]
    obtained_at: float = field(default_factory=time.time)

    @property
    def access_token(self) -> str:
        return self.tokens["access_token"]

    @property
    def refresh_token(self) -> str:
        return self.tokens["refresh_token"]

    @property
    def access_expires_at(self) -> float:
        exp = jwt_expiry(self.access_token)
        if exp is not None:
            return exp
        return self.obtained_at + float(self.tokens.get("expires_in", 0))

    def seconds_left(self, now: float | None = None) -> float:
        return self.access_expires_at - (time.time() if now is None else now)

    def to_json(self) -> str:
        return json.dumps({
            "client_id": self.client_id,
            "token_endpoint": self.token_endpoint,
            "tokens": self.tokens,
            "obtained_at": self.obtained_at,
        })

    @classmethod
    def from_json(cls, raw: str) -> TokenState:
        d = json.loads(raw)
        return cls(d["client_id"], d["token_endpoint"], d["tokens"], float(d["obtained_at"]))


class TokenStore:
    """The session as one SSM SecureString parameter (encrypted with aws/ssm)."""

    def __init__(self, parameter_name: str, ssm_client: Any) -> None:
        self.name = parameter_name
        self.ssm = ssm_client

    def load(self) -> TokenState:
        try:
            resp = self.ssm.get_parameter(Name=self.name, WithDecryption=True)
        except self.ssm.exceptions.ParameterNotFound as e:
            raise RobinhoodAuthError(
                f"no Robinhood session stored at {self.name}; run scripts/pipeline_setup.py login"
            ) from e
        return TokenState.from_json(resp["Parameter"]["Value"])

    def save(self, state: TokenState) -> None:
        self.ssm.put_parameter(
            Name=self.name, Value=state.to_json(), Type="SecureString", Overwrite=True,
        )


def refresh(state: TokenState, transport: Transport = urllib_transport) -> TokenState:
    """Exchange the refresh token for a new session. The old refresh token is
    invalid afterwards, so persist the returned state before doing anything else."""
    body = urllib.parse.urlencode({
        "grant_type": "refresh_token",
        "refresh_token": state.refresh_token,
        "client_id": state.client_id,
        "resource": RESOURCE,
    }).encode()
    status, _, raw = transport(
        "POST", state.token_endpoint,
        {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}, body,
    )
    if status in (400, 401, 403):
        raise RobinhoodAuthError(f"refresh rejected ({status}): {raw[:200]!r}")
    if status >= 300:
        raise RobinhoodError(f"refresh failed ({status}): {raw[:200]!r}")
    tokens = json.loads(raw)
    if "refresh_token" not in tokens:  # not rotated: keep the one we have
        tokens["refresh_token"] = state.refresh_token
    return TokenState(state.client_id, state.token_endpoint, tokens, time.time())


# --- Authorization-code flow (browser login; used by scripts/pipeline_setup.py) --- #


def discover(transport: Transport = urllib_transport) -> dict[str, Any]:
    status, _, raw = transport("GET", AUTH_METADATA_URL, {"Accept": "application/json"}, None)
    if status != 200:
        raise RobinhoodError(f"authorization metadata unavailable ({status})")
    return json.loads(raw)


def register_client(meta: dict[str, Any], redirect_uri: str,
                    transport: Transport = urllib_transport) -> str:
    body = json.dumps({
        "client_name": CLIENT_NAME,
        "redirect_uris": [redirect_uri],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",
        "scope": "internal",
    }).encode()
    status, _, raw = transport("POST", meta["registration_endpoint"],
                               {"Content-Type": "application/json"}, body)
    if status >= 300:
        raise RobinhoodError(f"client registration failed ({status}): {raw[:200]!r}")
    return json.loads(raw)["client_id"]


def pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    return verifier, challenge.rstrip(b"=").decode()


def authorization_url(meta: dict[str, Any], client_id: str, redirect_uri: str,
                      state: str, challenge: str) -> str:
    return meta["authorization_endpoint"] + "?" + urllib.parse.urlencode({
        "response_type": "code", "client_id": client_id, "redirect_uri": redirect_uri,
        "scope": "internal", "state": state, "code_challenge": challenge,
        "code_challenge_method": "S256", "resource": RESOURCE,
    })


def exchange_code(meta: dict[str, Any], client_id: str, code: str, redirect_uri: str,
                  verifier: str, transport: Transport = urllib_transport) -> TokenState:
    body = urllib.parse.urlencode({
        "grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
        "client_id": client_id, "code_verifier": verifier, "resource": RESOURCE,
    }).encode()
    status, _, raw = transport("POST", meta["token_endpoint"],
                               {"Content-Type": "application/x-www-form-urlencoded"}, body)
    if status >= 300:
        raise RobinhoodAuthError(f"code exchange failed ({status}): {raw[:200]!r}")
    return TokenState(client_id, meta["token_endpoint"], json.loads(raw), time.time())


# ---------------------------------------------------------------------- #
# MCP client
# ---------------------------------------------------------------------- #


def _parse_rpc_body(headers: dict[str, str], raw: bytes, request_id: int) -> dict[str, Any]:
    """Pull the JSON-RPC response with `request_id` out of a JSON or SSE body."""
    text = raw.decode()
    if headers.get("content-type", "").startswith("text/event-stream"):
        for line in text.splitlines():
            if line.startswith("data:"):
                msg = json.loads(line[5:].strip())
                if msg.get("id") == request_id:
                    return msg
        raise RobinhoodError(f"no response for request {request_id} in event stream")
    msg = json.loads(text)
    if isinstance(msg, list):  # batched
        msg = next(m for m in msg if m.get("id") == request_id)
    return msg


class McpClient:
    """Minimal MCP streamable-HTTP client: initialize once, then call tools."""

    RETRY_STATUSES = (429, 500, 502, 503, 504)
    # Robinhood reports throttling as a tool error, not an HTTP 429.
    RATE_LIMIT_MARKER = "RATE_LIMITED"

    def __init__(self, access_token: str, *, url: str = RESOURCE,
                 transport: Transport = urllib_transport, retries: int = 3,
                 backoff_s: float = 1.0, rate_limit_retries: int = 6,
                 rate_limit_backoff_s: float = 5.0,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.url = url
        self.token = access_token
        self.transport = transport
        self.retries = retries
        self.backoff_s = backoff_s
        self.rate_limit_retries = rate_limit_retries
        self.rate_limit_backoff_s = rate_limit_backoff_s
        self.sleep = sleep
        self.session_id: str | None = None
        self._next_id = 0
        self.calls = 0
        self.rate_limited = 0

    def _send(self, payload: dict[str, Any]) -> tuple[int, dict[str, str], bytes]:
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        body = json.dumps(payload).encode()
        for attempt in range(self.retries + 1):
            try:
                status, resp_headers, raw = self.transport("POST", self.url, headers, body)
            except TRANSIENT_ERRORS as e:
                if attempt == self.retries:
                    raise RobinhoodError(f"MCP request failed after {attempt + 1} tries: {e!r}") from e
            else:
                if status not in self.RETRY_STATUSES or attempt == self.retries:
                    break
            self.sleep(self.backoff_s * 2 ** attempt)
        if status in (401, 403):
            raise RobinhoodAuthError(f"MCP request unauthorized ({status}); session expired?")
        if status >= 300:
            raise RobinhoodError(f"MCP request failed ({status}): {raw[:200]!r}")
        return status, resp_headers, raw

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        rid = self._next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        _, headers, raw = self._send(payload)
        if method == "initialize" and "mcp-session-id" in headers:
            self.session_id = headers["mcp-session-id"]
        msg = _parse_rpc_body(headers, raw, rid)
        if "error" in msg:
            raise RobinhoodError(f"{method} failed: {msg['error']}")
        return msg["result"]

    def initialize(self) -> dict[str, Any]:
        result = self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "pm-pipeline", "version": "1"},
        })
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return result

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call a tool and return its JSON payload (the server's `data` + `guide`).

        Rate-limit errors are retried with exponential backoff (5s, 10s, 20s...,
        about 5 minutes in total by default) before giving up.
        """
        if self.session_id is None and self._next_id == 0:
            self.initialize()
        for attempt in range(self.rate_limit_retries + 1):
            self.calls += 1
            result = self._request("tools/call", {"name": name, "arguments": arguments})
            text = "".join(c.get("text", "") for c in result.get("content", [])
                           if c.get("type") == "text")
            if not result.get("isError"):
                return json.loads(text)
            if self.RATE_LIMIT_MARKER not in text or attempt == self.rate_limit_retries:
                raise RobinhoodToolError(f"{name}: {text[:300]}")
            self.rate_limited += 1
            self.sleep(self.rate_limit_backoff_s * 2 ** attempt)
        raise AssertionError("unreachable")
