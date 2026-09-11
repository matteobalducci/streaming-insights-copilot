"""Orchestrates one question: NL -> SQL -> validate -> run -> result.

The SQL generator is injected, so the whole execution + guardrail path can be
exercised in tests and CI with a stub — no API key required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import pandas as pd

from .backends import Backend, get_backend
from .guardrails import enforce_limit, validate_sql
from .llm import question_to_sql

# A SQL generator takes (question, dialect) and returns {"sql", "explanation"}.
SqlGenerator = Callable[[str, str], dict]


@dataclass
class Answer:
    question: str
    sql: str
    explanation: str
    rows: pd.DataFrame


class Copilot:
    def __init__(self, backend: Optional[Backend] = None, sql_generator: Optional[SqlGenerator] = None):
        self.backend = backend or get_backend()
        # Default generator calls Claude; tests inject a stub.
        self.generate = sql_generator or (lambda q, d: question_to_sql(q, dialect=d))

    def ask(self, question: str, max_rows: int = 1000) -> Answer:
        result = self.generate(question, self.backend.dialect)
        sql = validate_sql(result["sql"], dialect=self.backend.dialect)  # raises on unsafe SQL
        sql = enforce_limit(sql, max_rows, dialect=self.backend.dialect)
        rows = self.backend.run(sql)
        return Answer(question=question, sql=sql, explanation=result.get("explanation", ""), rows=rows)
