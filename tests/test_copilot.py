"""Tests for the guardrails and the end-to-end execution path.

No Anthropic API key required: the SQL generator is stubbed, so these exercise
validation + DuckDB execution deterministically (and run in CI).
"""

import pytest

from copilot import Copilot, UnsafeQueryError, validate_sql
from copilot.guardrails import enforce_limit


# --- guardrails -------------------------------------------------------
def test_allows_plain_select():
    assert validate_sql("SELECT stream_source FROM fct_streams").lower().startswith("select")


def test_allows_cte():
    validate_sql("WITH x AS (SELECT 1 FROM dim_track) SELECT * FROM x")


@pytest.mark.parametrize("bad", [
    "DROP TABLE fct_streams",
    "DELETE FROM dim_track",
    "UPDATE fct_streams SET is_skipped = TRUE",
    "SELECT 1; DELETE FROM dim_track",          # stacked statement
    "INSERT INTO dim_track VALUES (1)",
    "SELECT * FROM secret_users",               # not in the allow-list
    "",
])
def test_rejects_unsafe(bad):
    with pytest.raises(UnsafeQueryError):
        validate_sql(bad)


def test_enforce_limit_adds_and_respects():
    assert "LIMIT 1000" in enforce_limit("SELECT 1 FROM dim_track")
    assert enforce_limit("SELECT 1 FROM dim_track LIMIT 5").count("LIMIT") == 1


# --- guardrail bypasses found in the 11/09 checkup audit ---------------
def test_rejects_comma_join_to_unlisted_table():
    # A regex that only checks identifiers after FROM/JOIN never sees the
    # second table in a comma join — this used to sail through validation.
    with pytest.raises(UnsafeQueryError):
        validate_sql("SELECT * FROM fct_streams, dim_user_secret")


def test_rejects_table_reached_through_subquery():
    with pytest.raises(UnsafeQueryError):
        validate_sql(
            "SELECT a.user_id FROM fct_streams a, information_schema.tables b"
        )


def test_allows_semicolon_inside_a_string_literal():
    # A naive `";" in sql` check used to reject this as "multiple statements"
    # even though it's one valid query with a semicolon inside a literal.
    validate_sql("SELECT 'a;b' AS x")


@pytest.mark.parametrize("bad", [
    "SELECT * FROM read_csv_auto('/etc/passwd')",           # table-valued function reads arbitrary files
    "SELECT * FROM parquet_scan('/etc/passwd')",
    "SELECT * FROM read_json_auto('/etc/passwd')",
    "SELECT * FROM glob('/etc/*')",
    "SELECT * FROM sqlite_scan('/etc/passwd', 'x')",
    "SELECT * FROM duckdb_tables()",                        # DuckDB metadata table functions
    "SELECT * FROM duckdb_settings()",
    "SELECT * FROM pragma_version()",
    "SELECT read_text('/etc/passwd') AS leaked",            # scalar function, no FROM at all
    "SELECT getenv('ANTHROPIC_API_KEY') AS leaked_key",     # reads process env vars (secrets)
    "SELECT current_setting('threads')",
    "SELECT * FROM fct_streams, LATERAL read_csv_auto(track_title) AS r",
    "SELECT * FROM fct_streams UNION ALL SELECT track_title FROM read_csv_auto('/etc/passwd')",
])
def test_rejects_table_valued_and_unrecognized_functions(bad):
    # 11/09 audit round 2: `t.name` is '' for a table wrapping a function
    # call (e.g. read_csv_auto('/etc/passwd')), and the old check silently
    # dropped empty names before the allow-list comparison — so any DuckDB
    # table function, or a bare scalar call like getenv()/read_text() that
    # never produces an exp.Table at all, sailed straight through and read
    # arbitrary local files (or process env vars) into the answer.
    with pytest.raises(UnsafeQueryError):
        validate_sql(bad, dialect="duckdb")


@pytest.mark.parametrize("bad", [
    'SELECT "current_setting"(\'threads\') AS leaked',   # quoted identifier form of a function call
    'SELECT "read_csv_auto"(\'/etc/passwd\')',
])
def test_rejects_quoted_identifier_function_calls(bad):
    # 11/09 audit round 2 (second gap): the first fix's Anonymous-call check
    # filtered on `isinstance(a.this, str)`, but a double-quoted function
    # name (`"current_setting"(...)`) parses `.this` as an exp.Identifier,
    # not a str — so the filter silently skipped exactly the nodes it was
    # meant to catch and this form of the same attack still executed
    # end-to-end against a live DuckDB connection.
    with pytest.raises(UnsafeQueryError):
        validate_sql(bad, dialect="duckdb")


@pytest.mark.parametrize("bad", [
    "SELECT version()",
    "SELECT current_database()",
    "SELECT current_user",
    "SELECT current_schema()",
    "SELECT session_user()",
])
def test_rejects_engine_introspection_functions(bad):
    # 11/09 audit round 3: sqlglot gives VERSION(), CURRENT_DATABASE(),
    # CURRENT_USER, etc. their own dedicated expression classes instead of
    # routing them through exp.Anonymous (they're common across many SQL
    # dialects) — so the "block unrecognized functions" check never saw
    # them. Confirmed executing end-to-end and returning real engine/
    # session info through a live DuckDB connection.
    with pytest.raises(UnsafeQueryError):
        validate_sql(bad, dialect="duckdb")


def test_rejects_malformed_sql_without_leaking_a_raw_tokenizer_error():
    # 11/09 audit round 3: malformed SQL (an unterminated block comment)
    # fails at sqlglot's tokenizer stage with a TokenError, a sibling of
    # ParseError under the shared SqlglotError base — not a ParseError
    # itself. The old `except sqlglot.errors.ParseError` missed it, so this
    # input crashed straight past the guardrail as an uncaught TokenError
    # instead of the UnsafeQueryError every caller is meant to catch.
    with pytest.raises(UnsafeQueryError):
        validate_sql("SELECT 1/*", dialect="duckdb")


def test_allows_legitimate_current_date_time_functions():
    # The introspection blocklist must not catch ordinary date/time
    # functions a business question can legitimately need.
    validate_sql("SELECT CURRENT_DATE", dialect="duckdb")
    validate_sql("SELECT CURRENT_TIMESTAMP", dialect="duckdb")
    validate_sql("SELECT EXTRACT(year FROM listen_date) FROM fct_streams", dialect="duckdb")


@pytest.mark.parametrize("bad,dialect", [
    ("SELECT * FROM `some-other-project`.`other_dataset`.`fct_streams`", "bigquery"),
    ("SELECT * FROM `bigquery-public-data`.samples.fct_streams", "bigquery"),
    ("SELECT * FROM `evil-project`.streaming.fct_streams", "bigquery"),
    ("SELECT * FROM other_db.other_schema.fct_streams", "duckdb"),
])
def test_rejects_table_name_squatting_in_a_different_project_or_dataset(bad, dialect):
    # 11/09 audit round 4: the allow-list only compared the bare table name
    # (the last part of a qualified reference), so a query fully-qualifying
    # an allowed name under a *different* project/dataset —
    # `` `some-other-project`.`other_dataset`.`fct_streams` `` — passed
    # validation. On the BigQuery backend, run() only rewrites the exact
    # `streaming.<table>` form the model is instructed to use, so a
    # differently-qualified reference like this reaches BigQuery unrewritten
    # and resolves against whatever project/dataset the query names, not
    # just the one this app is meant to read from.
    with pytest.raises(UnsafeQueryError):
        validate_sql(bad, dialect=dialect)


@pytest.mark.parametrize("bad", [None, 123, ["SELECT 1"], {"sql": "SELECT 1"}])
def test_rejects_non_string_input_without_crashing(bad):
    # 11/09 audit round 6: the SQL generator is an injectable callable by
    # design (engine.py's whole point is that tests/callers can swap it for
    # a stub) — a broken one returning None/a non-string used to raise a raw
    # AttributeError ('int' object has no attribute 'strip') straight past
    # this guardrail instead of the UnsafeQueryError every caller catches.
    with pytest.raises(UnsafeQueryError):
        validate_sql(bad)


def test_allows_the_documented_bigquery_dataset_qualifier():
    # schema.py instructs the model to write BigQuery tables as
    # `streaming.<table>` — that specific, single-dataset qualified form
    # (case-insensitively) must keep working.
    validate_sql("SELECT * FROM `streaming.fct_streams`", dialect="bigquery")
    validate_sql("SELECT * FROM STREAMING.fct_streams", dialect="bigquery")


def test_enforce_limit_counts_inner_subquery_limit_separately():
    # A subquery's own LIMIT caps the subquery, not the outer result set —
    # the old `\blimit\b` search anywhere in the string treated it as if the
    # outer query already had a cap, and skipped adding one.
    capped = enforce_limit(
        "SELECT * FROM (SELECT * FROM fct_streams LIMIT 5) t JOIN dim_user u ON 1=1"
    )
    assert "LIMIT 1000" in capped


def test_enforce_limit_caps_an_existing_but_oversized_limit():
    # 11/09 audit round 7: enforce_limit only ever *added* a LIMIT when the
    # outer query had none — an outer LIMIT of any size, however huge, was
    # left completely untouched, defeating the bounded-result-set guarantee
    # this function exists to provide (unbounded on a real BigQuery-scale
    # fact table, not just a local demo annoyance).
    capped = enforce_limit("SELECT * FROM fct_streams LIMIT 999999999999", max_rows=1000)
    assert "LIMIT 1000" in capped
    assert "999999999999" not in capped


def test_enforce_limit_leaves_a_tighter_existing_limit_untouched():
    # A query that already asks for fewer rows than the cap (e.g. "top 10")
    # must be left exactly as the model wrote it.
    assert enforce_limit("SELECT * FROM fct_streams LIMIT 10", max_rows=1000) == \
        "SELECT * FROM fct_streams LIMIT 10"


def test_enforce_limit_handles_limit_all():
    # 11/09 audit round 8: `LIMIT ALL` (Postgres-style "no limit", which real
    # DuckDB accepts) parses to no `limit` arg at all in sqlglot's tree, so
    # the old string-concatenation path treated the query as limit-free and
    # bolted `LIMIT 1000` onto text that still read `...LIMIT ALL` — a
    # malformed two-LIMIT statement that DuckDB rejected with a raw,
    # uncaught ParserException instead of a bounded, valid query.
    capped = enforce_limit("SELECT * FROM fct_streams LIMIT ALL", max_rows=1000, dialect="duckdb")
    assert capped == "SELECT * FROM fct_streams LIMIT 1000"


def test_ask_bounds_a_limit_all_query_end_to_end():
    cop = Copilot(sql_generator=_stub("SELECT * FROM fct_streams LIMIT ALL"))
    ans = cop.ask("dump everything, no limit", max_rows=1000)
    assert len(ans.rows) <= 1000


def test_rejects_pathologically_nested_query_without_crashing():
    # 11/09 audit round 9: sqlglot's parser is recursive descent, so a query
    # with a few hundred nested subqueries blows the interpreter's call
    # stack while parsing — a raw, uncaught RecursionError, not the
    # UnsafeQueryError every caller is meant to catch.
    nested = "SELECT 1"
    for _ in range(300):
        nested = f"SELECT * FROM ({nested}) t"
    with pytest.raises(UnsafeQueryError):
        validate_sql(nested, dialect="duckdb")


# --- end-to-end (stubbed LLM, real DuckDB) ----------------------------
def _stub(sql):
    return lambda q, d: {"sql": sql, "explanation": "test"}


def test_ask_runs_query_on_sample():
    cop = Copilot(sql_generator=_stub(
        "SELECT stream_source, AVG(CAST(is_skipped AS INT)) AS skip "
        "FROM fct_streams GROUP BY stream_source"
    ))
    ans = cop.ask("skip rate by source")
    assert set(ans.rows["stream_source"]) == {"Algorithmic", "Editorial", "Search"}
    # The dataset's defining property: algorithmic sources are skipped most.
    by = ans.rows.set_index("stream_source")["skip"]
    assert by["Algorithmic"] > by["Editorial"]


def test_ask_joins_user_dimension():
    cop = Copilot(sql_generator=_stub(
        "SELECT u.subscription_plan, COUNT(*) AS n "
        "FROM fct_streams s JOIN dim_user u ON s.user_id = u.user_id "
        "GROUP BY u.subscription_plan"
    ))
    ans = cop.ask("streams by subscription plan")
    assert "Free" in set(ans.rows["subscription_plan"])


def test_ask_blocks_unsafe_generation():
    cop = Copilot(sql_generator=_stub("DROP TABLE fct_streams"))
    with pytest.raises(UnsafeQueryError):
        cop.ask("delete everything")
