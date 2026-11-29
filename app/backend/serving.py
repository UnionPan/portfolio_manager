"""Model serving for the dashboard: the registered @champion of each model, loaded in this process.

    server = ModelServer()
    served = server.champion("vol-har")       # resolves the alias, loads (cached) the version
    served.model.predict(frame)                 # any MLflow pyfunc: HAR today, a network tomorrow
    server.run_artifact("vol-har", "backtest/predictions.parquet")   # a file of its training run

Training (pipeline/vol_pipeline, a Cloud Run job) registers versions and moves @champion; this
serves whatever @champion points to:

- Each version's files are downloaded once into data/cache/models/<name>/v<version>/ (a large
  checkpoint downloads once per promotion, not per restart), and loaded once per process.
- The alias is checked again after RECHECK_SECONDS, so a promotion (or a rollback, which is moving
  the alias back) reaches the dashboard without a restart.
- If the MLflow server can't be reached, the last version this machine loaded is served from the
  cache, marked as such; only a model never loaded here is an error.

Where MLflow is: MLFLOW_TRACKING_URI if set, else the local proxy on 127.0.0.1:5055 if it is up,
else the Cloud Run service itself with an identity token from the gcloud login (refreshed hourly),
so the dashboard doesn't need a terminal holding the proxy open.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "models"
RECHECK_SECONDS = 30 * 60
TOKEN_SECONDS = 50 * 60             # Google identity tokens last an hour
PROXY = "http://127.0.0.1:5055"
SERVICE = ("mlflow", "us-central1", "portfolio-manager-lake")   # Cloud Run service, region, project
ALIAS = "champion"


class ServingError(RuntimeError):
    """No version of a model can be served (never loaded here, and MLflow unreachable)."""


@dataclass(frozen=True)
class Served:
    name: str
    version: str
    model: Any                       # an mlflow.pyfunc.PyFuncModel
    tags: dict[str, str]             # the version's tags (pooling, scores, decision...)
    run_id: str | None
    source: str                      # "mlflow", or "cache" when MLflow was unreachable
    checked_at: float                # monotonic time the alias was last resolved


def mlflow_gcloud_config() -> Path:
    """The gcloud folder holding MLflow's own Google login (`just mlflow-login`), apart from the
    usual one: Cloud Run takes only a login issued to gcloud itself, and other Google tools can swap
    theirs into the usual folder. The justfile's PM_MLFLOW_GCLOUD has the same default."""
    return Path(os.environ.get("PM_MLFLOW_GCLOUD") or Path.home() / ".config" / "gcloud-portfolio-manager")


def _gcloud(*args: str, config: Path | None = None) -> str:
    env = {**os.environ, "CLOUDSDK_CONFIG": str(config)} if config else None
    return subprocess.run(["gcloud", *args], capture_output=True, text=True, check=True, timeout=60,
                          env=env).stdout.strip()


class Connection:
    """The tracking URI to use, with an identity token when talking to Cloud Run directly."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._token_at: float | None = None
        self._url: str | None = None

    def uri(self) -> str:
        if uri := os.environ.get("MLFLOW_TRACKING_URI"):
            return uri
        try:
            requests.get(f"{PROXY}/health", timeout=2).raise_for_status()
            return PROXY
        except requests.RequestException:
            pass
        if self._url is None:
            name, region, project = SERVICE
            self._url = _gcloud("run", "services", "describe", name, f"--region={region}", f"--project={project}",
                                "--format=value(status.url)")
        if self._token_at is None or self._clock() - self._token_at > TOKEN_SECONDS:
            try:
                token = _gcloud("auth", "print-identity-token", config=mlflow_gcloud_config())
            except subprocess.CalledProcessError:        # no login of its own yet (just mlflow-login)
                token = _gcloud("auth", "print-identity-token")
            os.environ["MLFLOW_TRACKING_TOKEN"] = token
            self._token_at = self._clock()
        return self._url


class ModelServer:
    def __init__(self, cache_dir: Path = CACHE_DIR, recheck_seconds: float = RECHECK_SECONDS,
                 connection: Connection | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.cache_dir = Path(cache_dir)
        self.recheck_seconds = recheck_seconds
        self._conn = connection or Connection(clock)
        self._clock = clock
        self._lock = threading.Lock()
        self._served: dict[str, Served] = {}
        self._errors: dict[str, str] = {}

    # ---- the alias, the version, the files ------------------------------- #

    def champion(self, name: str) -> Served:
        """The @champion of `name`, loaded; re-resolved after recheck_seconds."""
        with self._lock:
            have = self._served.get(name)
            if have is not None and self._clock() - have.checked_at < self.recheck_seconds:
                return have
            try:
                served = self._resolve(name, have)
                self._errors.pop(name, None)
            except Exception as exc:  # MLflow unreachable, no alias yet, download failed
                self._errors[name] = str(exc) or type(exc).__name__
                served = have or self._from_cache(name)
                if served is None:
                    raise ServingError(f"{name}: no @{ALIAS} could be loaded ({self._errors[name]})") from exc
                logger.warning(f"{name}: serving cached v{served.version} ({self._errors[name]})")
                served = Served(served.name, served.version, served.model, served.tags, served.run_id, "cache",
                                self._clock())
            self._served[name] = served
            return served

    def _resolve(self, name: str, have: Served | None) -> Served:
        import mlflow

        uri = self._conn.uri()
        # the registry URI must be given too: MLflow 3 otherwise falls back to a local sqlite registry
        client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
        mv = client.get_model_version_by_alias(name, ALIAS)
        if have is not None and have.version == str(mv.version):
            return Served(name, have.version, have.model, have.tags, have.run_id, "mlflow", self._clock())
        local = self._version_dir(name, str(mv.version))
        model_dir = local / "model"
        if not (model_dir / "MLmodel").exists():
            tmp = local / ".download"
            shutil.rmtree(tmp, ignore_errors=True)
            # straight from the bucket (the server doesn't relay files: --no-serve-artifacts)
            got = mlflow.artifacts.download_artifacts(
                artifact_uri=client.get_model_version_download_uri(name, mv.version), dst_path=str(tmp))
            shutil.rmtree(model_dir, ignore_errors=True)
            Path(got).rename(model_dir)
            shutil.rmtree(tmp, ignore_errors=True)
        model = mlflow.pyfunc.load_model(str(model_dir))
        meta = {"version": str(mv.version), "run_id": mv.run_id, "tags": dict(mv.tags)}
        (local / "version.json").write_text(json.dumps(meta, indent=1))
        (self.cache_dir / name / "champion.json").write_text(json.dumps(meta, indent=1))   # what to serve offline
        logger.info(f"{name}: serving v{mv.version}" + (f" (was v{have.version})" if have else ""))
        return Served(name, str(mv.version), model, dict(mv.tags), mv.run_id, "mlflow", self._clock())

    def _from_cache(self, name: str) -> Served | None:
        """The version this machine last served, if its files are still here."""
        import mlflow

        pointer = self.cache_dir / name / "champion.json"
        if not pointer.exists():
            return None
        meta = json.loads(pointer.read_text())
        model_dir = self._version_dir(name, meta["version"]) / "model"
        if not (model_dir / "MLmodel").exists():
            return None
        return Served(name, meta["version"], mlflow.pyfunc.load_model(str(model_dir)), meta["tags"],
                      meta.get("run_id"), "cache", self._clock())

    def _version_dir(self, name: str, version: str) -> Path:
        path = self.cache_dir / name / f"v{version}"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def run_artifact(self, name: str, path: str) -> Path:
        """A file the champion's training run logged (e.g. its backtest), cached with the version."""
        import mlflow

        served = self.champion(name)
        local = self._version_dir(name, served.version) / "run" / path
        if not local.exists():
            if served.run_id is None:
                raise ServingError(f"{name} v{served.version} has no training run to read {path} from")
            local.parent.mkdir(parents=True, exist_ok=True)
            got = mlflow.artifacts.download_artifacts(run_id=served.run_id, artifact_path=path,
                                                      dst_path=str(local.parent.parent / ".download"),
                                                      tracking_uri=self._conn.uri())
            shutil.move(got, local)
        return local

    def status(self) -> dict[str, Any]:
        """What is served, from where, and the last error per model (for the page)."""
        return {name: {"version": s.version, "source": s.source, "error": self._errors.get(name)}
                for name, s in self._served.items()}
