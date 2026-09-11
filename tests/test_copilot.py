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


def test_enforce_limit_counts_inner_subquery_limit_separately():
    # A subquery's own LIMIT caps the subquery, not the outer result set —
    # the old `\blimit\b` search anywhere in the string treated it as if the
    # outer query already had a cap, and skipped adding one.
    capped = enforce_limit(
        "SELECT * FROM (SELECT * FROM fct_streams LIMIT 5) t JOIN dim_user u ON 1=1"
    )
    assert "LIMIT 1000" in capped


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
