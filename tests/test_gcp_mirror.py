"""The GCP mirror's BigQuery schemas must match the pipeline's Parquet schemas."""

from __future__ import annotations

import sys
from pathlib import Path

GCP = Path(__file__).resolve().parent.parent / "pipeline" / "gcp"
sys.path.insert(0, str(GCP))

import schemas  # noqa: E402


def test_bigquery_schemas_match_lake_schemas() -> None:
    rendered = schemas.render()
    on_disk = {p.stem: p.read_text() for p in (GCP / "schemas").glob("*.json")}
    assert on_disk == rendered, "run: python pipeline/gcp/schemas.py"


def test_terraform_mirrors_every_lake_table() -> None:
    main_tf = (GCP / "main.tf").read_text()
    for table in schemas.lake.SCHEMAS:
        assert f"{table} " in main_tf or f"{table}=" in main_tf.replace(" ", "")


def test_terraform_exposes_every_versioned_table() -> None:
    main_tf = (GCP / "main.tf").read_text()
    versioned = main_tf.split("versioned = [")[1].split("]")[0]
    assert sorted(v.strip().strip('"') for v in versioned.split(",")) == sorted(schemas.lake.SNAPSHOT_TABLES)
