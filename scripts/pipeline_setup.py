"""Secrets for the cloud data pipeline, kept in SSM Parameter Store (encrypted).

    python scripts/pipeline_setup.py login          # browser login to Robinhood -> SSM
    python scripts/pipeline_setup.py set-fred-key   # FRED_API_KEY from .env -> SSM
    python scripts/pipeline_setup.py status         # what is stored, days left on the session
    python scripts/pipeline_setup.py import-token FILE   # an existing session JSON -> SSM

Run `login` once after the first deploy, and again only if the token keeper
ever alerts that the session is gone. Uses your normal AWS credentials
(AWS_PROFILE is honored). Never prints token or key values.
"""

from __future__ import annotations

import argparse
import http.server
import os
import secrets
import sys
import threading
import urllib.parse
import webbrowser
from pathlib import Path

import boto3
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

from data_stack import FRED_KEY_PARAMETER, TOKEN_PARAMETER  # noqa: E402
from pm_pipeline import robinhood as rh  # noqa: E402

REDIRECT_PORT = 8765
REDIRECT_URI = f"http://127.0.0.1:{REDIRECT_PORT}/callback"


def _ssm():
    return boto3.client("ssm")


def _wait_for_callback(expected_state: str, timeout_s: int = 300) -> str:
    result: dict[str, str] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            result.update({k: v[0] for k, v in qs.items()})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"Robinhood login received. You can close this tab.")

        def log_message(self, *args) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", REDIRECT_PORT), Handler)
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    thread.join(timeout_s)
    server.server_close()
    if "error" in result:
        raise SystemExit(f"authorization failed: {result.get('error')}: "
                         f"{result.get('error_description', '')}")
    if result.get("state") != expected_state or "code" not in result:
        raise SystemExit(f"no valid callback within {timeout_s}s")
    return result["code"]


def login(_: argparse.Namespace) -> None:
    meta = rh.discover()
    client_id = rh.register_client(meta, REDIRECT_URI)
    verifier, challenge = rh.pkce_pair()
    state = secrets.token_urlsafe(16)
    url = rh.authorization_url(meta, client_id, REDIRECT_URI, state, challenge)
    print("Opening the Robinhood login page. If no tab opens, visit:\n\n  " + url + "\n",
          flush=True)
    webbrowser.open(url)
    code = _wait_for_callback(state)
    session = rh.exchange_code(meta, client_id, code, REDIRECT_URI, verifier)
    rh.TokenStore(TOKEN_PARAMETER, _ssm()).save(session)
    print(f"Stored the session in {TOKEN_PARAMETER}; "
          f"access token valid for {session.seconds_left() / 86400:.1f} days.")


def import_token(args: argparse.Namespace) -> None:
    session = rh.TokenState.from_json(Path(args.file).read_text())
    rh.TokenStore(TOKEN_PARAMETER, _ssm()).save(session)
    print(f"Stored the session in {TOKEN_PARAMETER}; "
          f"access token valid for {session.seconds_left() / 86400:.1f} days.")


def set_fred_key(_: argparse.Namespace) -> None:
    load_dotenv(ROOT / ".env")
    key = os.getenv("FRED_API_KEY", "").strip()
    if not key:
        raise SystemExit("FRED_API_KEY is not set in .env")
    _ssm().put_parameter(Name=FRED_KEY_PARAMETER, Value=key, Type="SecureString", Overwrite=True)
    print(f"Stored the FRED key in {FRED_KEY_PARAMETER}.")


def status(_: argparse.Namespace) -> None:
    ssm = _ssm()
    try:
        session = rh.TokenStore(TOKEN_PARAMETER, ssm).load()
        print(f"{TOKEN_PARAMETER}: access token valid for "
              f"{session.seconds_left() / 86400:.1f} more days")
    except rh.RobinhoodAuthError:
        print(f"{TOKEN_PARAMETER}: missing (run `login`)")
    try:
        ssm.get_parameter(Name=FRED_KEY_PARAMETER)
        print(f"{FRED_KEY_PARAMETER}: present")
    except ssm.exceptions.ParameterNotFound:
        print(f"{FRED_KEY_PARAMETER}: missing (run `set-fred-key`)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("login").set_defaults(fn=login)
    sub.add_parser("set-fred-key").set_defaults(fn=set_fred_key)
    sub.add_parser("status").set_defaults(fn=status)
    imp = sub.add_parser("import-token")
    imp.add_argument("file")
    imp.set_defaults(fn=import_token)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
