"""Safety layer for model-generated SQL.

Text-to-SQL is only safe if the generated query cannot mutate data or reach
tables it shouldn't. Everything the LLM produces passes through `validate_sql`
before it touches a backend.
"""

import re

from .schema import ALLOWED_TABLES

# Statements that must never run — this is a read-only analytics tool.
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|MERGE|GRANT|"
    r"REVOKE|ATTACH|COPY|INSTALL|LOAD|PRAGMA|CALL|EXPORT)\b",
    re.IGNORECASE,
)


class UnsafeQueryError(ValueError):
    """Raised when generated SQL fails a safety check."""


def validate_sql(sql: str) -> str:
    """Return the query if it is a safe, single, read-only SELECT — else raise.

    Checks, in order: non-empty, single statement, SELECT/WITH only, no DML/DDL
    keywords, and only references tables from the schema allow-list.
    """
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        raise UnsafeQueryError("empty query")

    # Single statement only — a stray semicolon could smuggle a second command.
    if ";" in stripped:
        raise UnsafeQueryError("multiple statements are not allowed")

    lowered = stripped.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise UnsafeQueryError("only SELECT queries are allowed")

    if _FORBIDDEN.search(stripped):
        raise UnsafeQueryError("query contains a forbidden keyword")

    # CTE names (WITH x AS (...), y AS (...)) are query-local, not physical
    # tables — collect them so they don't trip the allow-list check.
    cte_names = {
        m.lower()
        for m in re.findall(r"(?:\bwith\s+|,\s*)([a-zA-Z_]\w*)\s+as\s*\(", stripped, re.IGNORECASE)
    }

    # Every identifier that follows FROM/JOIN must be an allow-listed table or CTE.
    referenced = {
        t.lower().strip("`")
        for t in re.findall(r"\b(?:from|join)\s+([`\w\.]+)", stripped, re.IGNORECASE)
    }
    referenced = {t.split(".")[-1] for t in referenced}  # strip schema qualifier
    unknown = referenced - ALLOWED_TABLES - cte_names
    if unknown:
        raise UnsafeQueryError(f"query references unknown table(s): {', '.join(sorted(unknown))}")

    return stripped


def enforce_limit(sql: str, max_rows: int = 1000) -> str:
    """Append a LIMIT if the query has none, so a broad question can't stream
    the whole fact table back into the UI."""
    if re.search(r"\blimit\b", sql, re.IGNORECASE):
        return sql
    return f"{sql}\nLIMIT {max_rows}"
