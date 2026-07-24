"""The star-schema description handed to the model for text-to-SQL.

Keeping this in one place means the prompt, the guardrails, and the backends
all agree on exactly which tables and columns exist.
"""

# Tables the model is allowed to query. The guardrail layer enforces this.
ALLOWED_TABLES = {"fct_streams", "dim_user", "dim_track", "dim_platform", "dim_time"}

# A compact, model-friendly description of the star schema. Written for the LLM,
# not for humans — every column the model may reference appears here.
SCHEMA_PROMPT = """\
You are querying a music-streaming analytics warehouse with a star schema.
Grain of fct_streams: one row per listening event.

TABLE fct_streams
  user_id             INTEGER   -- FK -> dim_user.user_id
  track_id            INTEGER   -- FK -> dim_track.track_id
  platform_id         INTEGER   -- FK -> dim_platform.platform_id
  listen_date         DATE      -- FK -> dim_time.time_key
  listen_hour         INTEGER   -- 0..23
  device_type         VARCHAR   -- 'Mobile iOS','Mobile Android','Tablet','Desktop','Smart Speaker'
  connection_type     VARCHAR   -- 'Wifi','Cellular','Offline'
  stream_source       VARCHAR   -- 'Algorithmic','Editorial','Search'
  is_skipped          BOOLEAN
  is_liked            BOOLEAN
  listen_duration_sec INTEGER
  royalty_cost        DOUBLE
  revenue_generated   DOUBLE

TABLE dim_user
  user_id           INTEGER
  country           VARCHAR   -- 'USA','Italy','UK','France','Brazil','Germany'
  signup_date       DATE
  subscription_plan VARCHAR   -- 'Free','Premium Individual','Premium Student','Premium Family'
  signup_channel    VARCHAR
  churn_date        DATE      -- NULL/after period = still active (use for retention)

TABLE dim_track
  track_id           INTEGER
  track_title        VARCHAR
  artist_id          INTEGER
  main_genre         VARCHAR
  release_date       DATE
  bpm                INTEGER
  energy             DOUBLE    -- audio features, 0..1
  valence            DOUBLE
  danceability       DOUBLE
  total_duration_sec INTEGER

TABLE dim_platform
  platform_id        INTEGER
  service_name       VARCHAR   -- 'Spotify','Apple Music','YouTube Music','SoundCloud'

TABLE dim_time
  time_key           DATE
  year               INTEGER
  month              INTEGER
  day_of_week        VARCHAR
  is_weekend         BOOLEAN

Notes for good answers:
- "Skip rate" = AVG(CAST(is_skipped AS INTEGER)) — express as a percentage.
- "Completion" = listen_duration_sec / dim_track.total_duration_sec.
- "RPM" = SUM(revenue_generated) / COUNT(DISTINCT user_id) * 1000.
- "Retention" uses dim_user.churn_date (not just who streamed).
- Join fct_streams.listen_date = dim_time.time_key for calendar attributes.
- Subscription plan and country live on dim_user (join on user_id).
"""


def schema_for(dialect: str) -> str:
    """Return the schema prompt with a one-line dialect hint."""
    hint = {
        "duckdb": "Target dialect: DuckDB / standard SQL. Use CAST(x AS INTEGER).",
        "bigquery": "Target dialect: BigQuery Standard SQL. Reference tables as `streaming.<table>`.",
    }.get(dialect, "Target dialect: standard SQL.")
    return f"{SCHEMA_PROMPT}\n{hint}"
