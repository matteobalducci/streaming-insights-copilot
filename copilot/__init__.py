"""Streaming Insights Copilot — natural-language questions over a streaming warehouse."""
from .engine import Copilot, Answer
from .backends import get_backend, DuckDBBackend, BigQueryBackend
from .guardrails import validate_sql, UnsafeQueryError

__all__ = ["Copilot", "Answer", "get_backend", "DuckDBBackend", "BigQueryBackend", "validate_sql", "UnsafeQueryError"]
