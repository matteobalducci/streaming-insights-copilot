"""Query backends: DuckDB (local, zero-setup) and BigQuery (production).

The Copilot generates dialect-appropriate SQL; the backend just runs it and
returns a pandas DataFrame. Same interface either way.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import pandas as pd


class Backend(ABC):
    dialect: str

    @abstractmethod
    def run(self, sql: str) -> pd.DataFrame: ...


class DuckDBBackend(Backend):
    """Runs SQL over the CSVs in-process — no server, no cloud. The star-schema
    table names are registered as views so generated SQL just works."""

    dialect = "duckdb"

    def __init__(self, data_dir: str = "data"):
        import duckdb

        full = os.path.join(data_dir, "F_Streams.csv")
        fact = full if os.path.exists(full) else os.path.join(data_dir, "sample", "F_Streams_sample.csv")

        self.con = duckdb.connect(database=":memory:")
        self.con.execute(f"CREATE VIEW fct_streams  AS SELECT * FROM read_csv_auto('{fact}')")
        self.con.execute(f"CREATE VIEW dim_user     AS SELECT * FROM read_csv_auto('{os.path.join(data_dir, 'D_Users.csv')}')")
        self.con.execute(f"CREATE VIEW dim_track    AS SELECT * FROM read_csv_auto('{os.path.join(data_dir, 'D_Tracks.csv')}')")
        self.con.execute(f"CREATE VIEW dim_platform AS SELECT * FROM read_csv_auto('{os.path.join(data_dir, 'D_Platform.csv')}')")
        self.con.execute(f"CREATE VIEW dim_time     AS SELECT * FROM read_csv_auto('{os.path.join(data_dir, 'D_Time.csv')}')")

    def run(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).fetchdf()


class BigQueryBackend(Backend):
    """Runs SQL against a real BigQuery dataset (the warehouse built in the
    companion music-streaming-analytics project)."""

    dialect = "bigquery"

    def __init__(self, project: str | None = None, dataset: str = "streaming"):
        from google.cloud import bigquery

        self.project = project or os.environ["GOOGLE_CLOUD_PROJECT"]
        self.dataset = dataset
        self.client = bigquery.Client(project=self.project)

    def run(self, sql: str) -> pd.DataFrame:
        # Qualify bare table names with project.dataset for BigQuery.
        for t in ("fct_streams", "dim_user", "dim_track", "dim_platform", "dim_time"):
            sql = sql.replace(f"`streaming.{t}`", f"`{self.project}.{self.dataset}.{t}`")
        return self.client.query(sql).to_dataframe()


def get_backend(name: str | None = None, **kwargs) -> Backend:
    """Factory. Defaults to DuckDB so the app runs with zero configuration."""
    name = (name or os.environ.get("COPILOT_BACKEND", "duckdb")).lower()
    if name == "bigquery":
        return BigQueryBackend(**kwargs)
    return DuckDBBackend(**kwargs)
