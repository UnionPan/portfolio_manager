"""Generate BigQuery schemas for the GCP tables from the pipelines' Parquet schemas.

    python pipeline/gcp/schemas.py        # rewrites pipeline/gcp/schemas/*.json

The AWS collectors write Parquet with the pyarrow schemas in
pm_pipeline/lake.py, and the forecast job with the one in
vol_pipeline/settings.py; BigQuery reads the same files, so its table
schemas are derived from them rather than maintained by hand. A test fails
if the JSON files drift from the code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from pm_pipeline import lake  # noqa: E402
from vol_pipeline import settings as ml  # noqa: E402

OUT = HERE / "schemas"

# Partitioned tables get `dt` from the folder name (hive partitioning), so it
# is not part of the file schema.
PARTITIONED = (lake.BARS, lake.QUOTES, lake.EARNINGS)


def bq_type(t: pa.DataType) -> str:
    if pa.types.is_string(t):
        return "STRING"
    if pa.types.is_timestamp(t):
        return "TIMESTAMP"
    if pa.types.is_date(t):
        return "DATE"
    if pa.types.is_integer(t):
        return "INTEGER"
    if pa.types.is_floating(t):
        return "FLOAT"
    if pa.types.is_boolean(t):
        return "BOOLEAN"
    raise ValueError(f"no BigQuery mapping for {t}")


def bq_schema(schema: pa.Schema) -> list[dict[str, str]]:
    return [{"name": f.name, "type": bq_type(f.type), "mode": "NULLABLE"} for f in schema]


def render() -> dict[str, str]:
    tables = {**lake.SCHEMAS, "forecasts": ml.FORECASTS_SCHEMA, "backtest": ml.BACKTEST_SCHEMA,
              "forecast_scores": ml.SCORES_SCHEMA, "risk_scores": ml.RISK_SCORES_SCHEMA}
    return {name: json.dumps(bq_schema(schema), indent=2) + "\n" for name, schema in tables.items()}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, text in render().items():
        (OUT / f"{name}.json").write_text(text)
    print(f"wrote {len(render())} schemas to {OUT}")


if __name__ == "__main__":
    main()
