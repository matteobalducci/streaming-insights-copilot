"""Natural-language question -> SQL, using the Claude API.

Uses structured outputs so the model returns a typed {sql, explanation} object
rather than free text we'd have to scrape a code block out of.
"""

from __future__ import annotations

import json
import os

import anthropic

from .schema import schema_for

# Default to the most capable model; override with COPILOT_MODEL (e.g. a cheaper
# model for high-volume use).
DEFAULT_MODEL = os.environ.get("COPILOT_MODEL", "claude-opus-4-8")

_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "sql": {"type": "string", "description": "A single read-only SELECT query answering the question."},
        "explanation": {"type": "string", "description": "One sentence explaining what the query computes."},
    },
    "required": ["sql", "explanation"],
    "additionalProperties": False,
}

_SYSTEM = (
    "You translate business questions about music-streaming data into a single "
    "read-only SQL SELECT query. Never write INSERT/UPDATE/DELETE/DDL. Use only "
    "the tables and columns described. Prefer clear, correct SQL over clever SQL. "
    "Return percentages as ROUND(...,1) where a rate is asked for."
)


def question_to_sql(question: str, dialect: str = "duckdb", model: str | None = None) -> dict:
    """Return {"sql": ..., "explanation": ...} for a natural-language question.

    Requires Anthropic credentials in the environment (ANTHROPIC_API_KEY or an
    `ant auth login` profile).
    """
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model or DEFAULT_MODEL,
        max_tokens=1024,
        system=[
            {"type": "text", "text": _SYSTEM},
            {"type": "text", "text": schema_for(dialect), "cache_control": {"type": "ephemeral"}},
        ],
        output_config={"format": {"type": "json_schema", "schema": _OUTPUT_SCHEMA}},
        messages=[{"role": "user", "content": question}],
    )
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)
