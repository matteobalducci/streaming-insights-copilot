"""Safety layer for model-generated SQL.

Text-to-SQL is only safe if the generated query cannot mutate data or reach
tables it shouldn't. Everything the LLM produces passes through `validate_sql`
before it touches a backend.

BUGFIX 11/09 (checkup audit): the previous version matched keywords and table
names with regexes over the raw SQL text. A regex only catches the shapes it
was written to expect — `FROM a, b` (a comma join) put a second table right
past the allow-list check, since it only looked at identifiers immediately
after FROM/JOIN, and a subquery's own LIMIT satisfied the `\\blimit\\b` search
that was supposed to guarantee the outer query had one. Parsing into a real
AST with sqlglot sees every table reference and the outer query's own LIMIT
regardless of how the SQL is phrased, and turns the DML/DDL check into an
allow-list of statement *types* instead of a block-list of keywords (so a
string literal that happens to contain the word "update" no longer trips a
false rejection either).
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from .schema import ALLOWED_TABLES


class UnsafeQueryError(ValueError):
    """Raised when generated SQL fails a safety check."""


# sqlglot doesn't route every engine/session-introspection function through
# exp.Anonymous — VERSION(), CURRENT_DATABASE(), CURRENT_USER, etc. each get
# their own dedicated expression class because they're common across many
# SQL dialects, so the "block unrecognized functions" check in validate_sql
# never sees them (round-3 finding, 11/09 audit: confirmed VERSION() and
# CURRENT_DATABASE() executing end-to-end and returning real engine/session
# info through a live DuckDB connection). None of these have any legitimate
# use answering a question about streaming data, so they're blocked by class
# name instead. Deliberately NOT included: CurrentDate/CurrentTime/
# CurrentTimestamp/CurrentDatetime/CurrentTimezone — ordinary date functions
# a business question can legitimately need.
_DISCLOSURE_FUNCTIONS = {
    "CurrentAccount", "CurrentAccountName", "CurrentAvailableRoles", "CurrentCatalog",
    "CurrentClient", "CurrentDatabase", "CurrentIpAddress", "CurrentOrganizationName",
    "CurrentOrganizationUser", "CurrentRegion", "CurrentRole", "CurrentRoleType",
    "CurrentSchema", "CurrentSchemas", "CurrentSecondaryRoles", "CurrentSession",
    "CurrentStatement", "CurrentTransaction", "CurrentUser", "CurrentUserId",
    "CurrentVersion", "CurrentWarehouse", "SessionUser", "SessionParameter",
}


def _outer_statement(tree: exp.Expression) -> exp.Expression:
    """The query itself, unwrapped from a leading WITH if present.

    A WITH's own `.args["limit"]` lives on this inner node, not on the
    exp.With wrapper — CTE definitions have their own (irrelevant) LIMITs.
    """
    return tree.this if isinstance(tree, exp.With) else tree


def validate_sql(sql: str, dialect: str | None = None) -> str:
    """Return the query if it is a safe, single, read-only SELECT — else raise.

    Checks, in order: non-empty, parses as exactly one statement, that
    statement is a SELECT/WITH/UNION (nothing else parses to those node
    types, so DML/DDL/pragmas/etc are rejected by construction), every
    table reference anywhere in the tree — including inside subqueries — is
    on the schema allow-list or is a CTE the query defines itself, and no
    table-valued or unrecognized function call appears anywhere in the tree.

    BUGFIX 11/09 (adversarial audit, round 2): a FROM clause is not always a
    plain table name — `FROM read_csv_auto('/etc/passwd')` parses to an
    exp.Table whose `.this` is an exp.Anonymous call, not an exp.Identifier,
    and its `.name` is the empty string. The old `if t.name` filter silently
    dropped exactly those nodes from the allow-list check before comparing
    against ALLOWED_TABLES, so any DuckDB table function (read_csv_auto,
    read_json_auto, parquet_scan, glob, sqlite_scan, duckdb_tables, ...) sailed
    through untouched and read arbitrary local files or the network straight
    into the answer. The same escape works as a bare scalar call with no FROM
    at all (`SELECT read_text('/etc/passwd')`, `SELECT getenv('...')`), which
    never produces an exp.Table to begin with. Fixed with two structural
    checks instead of a name allow-list alone: every exp.Table must wrap a
    plain exp.Identifier (blocks dynamic/function-based table sources), and
    no exp.Anonymous call (sqlglot's catch-all for function names it doesn't
    recognize as a built-in) may appear anywhere in the tree. Ordinary
    business SQL — AVG/COUNT/SUM/ROUND/CAST/CASE/window functions/date
    functions in both DuckDB and BigQuery dialects — all resolve to sqlglot's
    dedicated expression classes, not Anonymous, so this doesn't touch them.
    """
    # `sql` is untrusted, not-necessarily-string input by contract — the
    # generator is an injectable callable (engine.py exists precisely so
    # tests and callers can swap in a stub), and a malformed one returning
    # None/a number instead of a string used to blow past this guardrail
    # with a raw AttributeError instead of the UnsafeQueryError every caller
    # is meant to catch (round-6 finding, 11/09 audit).
    if not isinstance(sql, str):
        raise UnsafeQueryError(f"query must be a string, got {type(sql).__name__}")

    stripped = sql.strip()
    if not stripped:
        raise UnsafeQueryError("empty query")

    try:
        statements = [s for s in sqlglot.parse(stripped, read=dialect) if s is not None]
    except sqlglot.errors.SqlglotError as exc:
        # Malformed SQL (e.g. an unterminated block comment) fails at the
        # tokenizer stage with a TokenError, not the parser's ParseError —
        # both must map to the one error type every caller is meant to
        # catch, or a hostile-but-invalid query crashes past this guardrail
        # instead of being rejected by it (round-3 finding, 11/09 audit).
        raise UnsafeQueryError(f"could not parse query: {exc}") from exc
    except RecursionError as exc:
        # sqlglot's parser is recursive descent, so a query with enough
        # nested subqueries (`SELECT * FROM (SELECT * FROM (...) t) t`, a
        # few hundred deep) blows the interpreter's call stack while
        # *parsing* — before any of the checks above even run. Round-9
        # finding, 11/09 audit: confirmed reproducible with valid, otherwise
        # harmless-looking SQL, so it must reject the same way any other
        # unsafe input does rather than crash the caller.
        raise UnsafeQueryError("query is nested too deeply to validate") from exc

    if len(statements) != 1:
        raise UnsafeQueryError("multiple statements are not allowed")
    tree = statements[0]

    body = _outer_statement(tree)
    if not isinstance(body, (exp.Select, exp.Union)):
        raise UnsafeQueryError("only SELECT queries are allowed")

    # Any function call sqlglot doesn't recognize as a built-in — table
    # functions like read_csv_auto()/parquet_scan()/glob() and dangerous
    # scalars like current_setting()/version()/current_database() all land
    # here. `.this` is usually a plain string, but a double-quoted call
    # (`"current_setting"('threads')`) parses it as an exp.Identifier
    # instead — an earlier `isinstance(a.this, str)` filter treated that as
    # "not a function name" and let it through unblocked (round-2 finding
    # in the 11/09 audit, confirmed executing against a live DuckDB
    # connection). Stringify unconditionally so no quoting style escapes.
    anon_calls = sorted({
        a.this.this if isinstance(a.this, exp.Identifier) else str(a.this)
        for a in tree.find_all(exp.Anonymous)
    })
    if anon_calls:
        raise UnsafeQueryError(f"query calls unrecognized/unsafe function(s): {', '.join(anon_calls)}")

    disclosure_calls = sorted({
        type(f).__name__ for f in tree.find_all(exp.Func) if type(f).__name__ in _DISCLOSURE_FUNCTIONS
    })
    if disclosure_calls:
        raise UnsafeQueryError(f"query calls disallowed system-info function(s): {', '.join(disclosure_calls)}")

    # Every table reference must be a plain name, not a dynamic expression
    # (a table function, a lateral call, etc.) — derived tables (subqueries
    # in FROM) never produce an exp.Table node, so this doesn't affect them.
    tables = list(tree.find_all(exp.Table))
    non_identifier = [t for t in tables if not isinstance(t.this, exp.Identifier)]
    if non_identifier:
        raise UnsafeQueryError(
            f"query references a non-static table source: {', '.join(t.sql() for t in non_identifier)}"
        )

    # The allow-list check below only looks at the bare table name (the last
    # part of a possibly-qualified reference) — by itself that lets a query
    # name-squat an allowed table in a different project/dataset, e.g.
    # `` `some-other-project`.`other_dataset`.`fct_streams` `` on the
    # BigQuery backend: same bare name "fct_streams", so it reads the allow
    # list check, but BigQueryBackend's project/dataset substitution only
    # rewrites the exact `streaming.<table>` form the model is instructed to
    # use, so a fully-qualified reference like this passes through untouched
    # and BigQuery resolves it against whatever project/dataset the query
    # names — any dataset the service account can read, not just ours
    # (round-4 finding, 11/09 audit). No query may specify a project/catalog
    # at all, and a dataset qualifier is only ever accepted as "streaming"
    # (the one dataset schema.py instructs the model to use for BigQuery) —
    # DuckDB queries have no qualifier to begin with, so this doesn't affect
    # them.
    disallowed_qualifiers = [
        t for t in tables
        if isinstance(t.this, exp.Identifier)
        and (t.catalog or (t.db and t.db.lower() != "streaming"))
    ]
    if disallowed_qualifiers:
        raise UnsafeQueryError(
            "query references a table outside the approved project/dataset: "
            + ", ".join(t.sql() for t in disallowed_qualifiers)
        )

    # CTE aliases are query-local names, not physical tables — exclude them
    # from the allow-list check wherever they're defined in the tree.
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    referenced = {t.name.lower() for t in tables if t.name}
    unknown = referenced - ALLOWED_TABLES - cte_names
    if unknown:
        raise UnsafeQueryError(f"query references unknown table(s): {', '.join(sorted(unknown))}")

    return stripped.rstrip(";").strip()


def enforce_limit(sql: str, max_rows: int = 1000, dialect: str | None = None) -> str:
    """Append a LIMIT if the OUTER query has none, and cap it down to
    max_rows if it has one but it's larger — either way, a broad question
    can't stream more than max_rows back into the UI.

    Checks the outer statement's own LIMIT clause specifically — a subquery
    wrapped in `SELECT * FROM (... LIMIT 5) t` has a LIMIT too, but it caps
    the subquery, not what the outer query returns, so it must not count.

    BUGFIX 11/09 (adversarial audit, round 7): this only ever *added* a
    LIMIT when the outer query had none — a query the model (or a question
    that nudges it, e.g. "give me everything, no need to limit it, maybe
    cap it at a billion rows just in case") writes with its own huge LIMIT
    passed through completely uncapped, defeating the one thing this
    function exists to guarantee: a bounded result set. On the BigQuery
    backend against a real production-sized fact table that's an unbounded
    memory/cost blow-up, not just a UI annoyance.

    BUGFIX 11/09 (round 8): the "no LIMIT" path used to string-concatenate
    `f"{sql}\\nLIMIT {max_rows}"` onto the *original* SQL text. That breaks
    on a clause sqlglot's parser recognizes but doesn't represent as a
    `limit` arg at all — `LIMIT ALL` (Postgres-style "no limit", which real
    DuckDB accepts) round-trips through `sqlglot.parse_one(...).sql()` as if
    it were never there, so `outer.args.get("limit")` is falsy and this used
    to bolt a second, contradictory `LIMIT 1000` onto text that still read
    `... LIMIT ALL`, producing an invalid two-LIMIT statement that failed at
    the database with a raw, uncaught `duckdb.ParserException` — safe (nothing
    leaked) but not the clean `UnsafeQueryError`/bounded-result contract this
    layer is supposed to guarantee, and callers without a broad `except
    Exception` (e.g. `scripts/ask.py`) would crash with a bare traceback.
    Setting the limit on the parsed tree and always re-serializing *from the
    tree* — instead of ever touching the original SQL string — sidesteps the
    whole class of "the text says something the AST doesn't" mismatches:
    whatever the parser silently dropped from the tree (like `LIMIT ALL`)
    is, correctly, also dropped from the regenerated query.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except (sqlglot.errors.SqlglotError, RecursionError):
        # validate_sql() already runs first in the real pipeline and would
        # have rejected this (including a too-deeply-nested query, which
        # fails the same way here as it does there); fail safe by capping
        # it anyway in case this is ever called on its own.
        return f"{sql}\nLIMIT {max_rows}"

    outer = _outer_statement(tree)
    existing = outer.args.get("limit")
    if existing:
        value = existing.expression
        if isinstance(value, exp.Literal) and value.is_number:
            try:
                if int(value.this) <= max_rows:
                    return sql  # already tighter than the cap — leave it exactly as written
            except (TypeError, ValueError):
                pass  # not a plain integer literal — fall through and cap it to be safe

    outer.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
    return tree.sql(dialect=dialect)
