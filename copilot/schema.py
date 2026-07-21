"""The star-schema description handed to the model for text-to-SQL.

Keeping this in one place means the prompt, the guardrails, and the backends
all agree on exactly which tables and columns exist.
"""

# Tables the model is allowed to query. The guardrail layer enforces this.
ALLOWED_TABLES = {"fct_streams", "dim_track", "dim_platform", "dim_time"}

# A compact, model-friendly description of the star schema. Written for the LLM,
# not for humans — every column the model may reference appears here.
SCHEMA_PROMPT = """\
You are querying a music-streaming analytics warehouse with a star schema.
Grain of fct_streams: one row per listening event.

TABLE fct_streams
  user_id             INTEGER   -- listener id
  track_id            INTEGER   -- FK -> dim_track.track_id
  platform_id         INTEGER   -- FK -> dim_platform.platform_id
  listen_date         DATE      -- FK -> dim_time.time_key
  listen_hour         INTEGER   -- 0..23
  stream_source       VARCHAR   -- one of 'Algorithmic','Editorial','Radio','Search'
  listen_duration_sec INTEGER
  is_skipped          BOOLEAN
  is_liked            BOOLEAN
  is_subscriber       BOOLEAN

TABLE dim_track
  track_id            INTEGER
  track_title         VARCHAR
  artist_id           INTEGER
  main_genre          VARCHAR
  total_duration_sec  INTEGER
  is_frontline        BOOLEAN   -- TRUE = new release, FALSE = back catalog

TABLE dim_platform
  platform_id         INTEGER
  service_name        VARCHAR   -- 'Spotify','Apple Music','YouTube Music','SoundCloud'

TABLE dim_time
  time_key            DATE
  year                INTEGER
  month               INTEGER
  day_of_week         VARCHAR
  is_weekend          BOOLEAN

Notes for good answers:
- "Skip rate" = AVG(CAST(is_skipped AS INT)) — express as a percentage.
- "Completion" = listen_duration_sec / dim_track.total_duration_sec.
- Join fct_streams.listen_date = dim_time.time_key for calendar attributes.
- Frontline vs catalog is dim_track.is_frontline.
"""


def schema_for(dialect: str) -> str:
    """Return the schema prompt with a one-line dialect hint."""
    hint = {
        "duckdb": "Target dialect: DuckDB / standard SQL. Use CAST(x AS INTEGER).",
        "bigquery": "Target dialect: BigQuery Standard SQL. Reference tables as `streaming.<table>`.",
    }.get(dialect, "Target dialect: standard SQL.")
    return f"{SCHEMA_PROMPT}\n{hint}"
