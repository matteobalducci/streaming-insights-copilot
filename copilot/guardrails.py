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
    types, so DML/DDL/pragmas/etc are rejected by construction), and every
    table reference anywhere in the tree — including inside subqueries — is
    on the schema allow-list or is a CTE the query defines itself.
    """
    stripped = sql.strip()
    if not stripped:
        raise UnsafeQueryError("empty query")

    try:
        statements = [s for s in sqlglot.parse(stripped, read=dialect) if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise UnsafeQueryError(f"could not parse query: {exc}") from exc

    if len(statements) != 1:
        raise UnsafeQueryError("multiple statements are not allowed")
    tree = statements[0]

    body = _outer_statement(tree)
    if not isinstance(body, (exp.Select, exp.Union)):
        raise UnsafeQueryError("only SELECT queries are allowed")

    # CTE aliases are query-local names, not physical tables — exclude them
    # from the allow-list check wherever they're defined in the tree.
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    referenced = {t.name.lower() for t in tree.find_all(exp.Table) if t.name}
    unknown = referenced - ALLOWED_TABLES - cte_names
    if unknown:
        raise UnsafeQueryError(f"query references unknown table(s): {', '.join(sorted(unknown))}")

    return stripped.rstrip(";").strip()


def enforce_limit(sql: str, max_rows: int = 1000, dialect: str | None = None) -> str:
    """Append a LIMIT if the OUTER query has none, so a broad question can't
    stream the whole fact table back into the UI.

    Checks the outer statement's own LIMIT clause specifically — a subquery
    wrapped in `SELECT * FROM (... LIMIT 5) t` has a LIMIT too, but it caps
    the subquery, not what the outer query returns, so it must not count.
    """
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.ParseError:
        # validate_sql() already runs first in the real pipeline and would
        # have rejected this; fail safe by capping it anyway.
        return f"{sql}\nLIMIT {max_rows}"

    outer = _outer_statement(tree)
    if outer.args.get("limit"):
        return sql
    return f"{sql}\nLIMIT {max_rows}"
