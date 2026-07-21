"""Ask the Copilot a question from the command line.

    python scripts/ask.py "which genres have the highest completion rate?"

Requires Anthropic credentials (ANTHROPIC_API_KEY or an `ant auth login`
profile). Defaults to the local DuckDB sample; set COPILOT_BACKEND=bigquery for
the real warehouse.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from copilot import Copilot  # noqa: E402


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('usage: python scripts/ask.py "<your question>"')
    question = " ".join(sys.argv[1:])

    answer = Copilot().ask(question)
    print(f"\nQ: {answer.question}")
    print(f"→ {answer.explanation}\n")
    print(answer.rows.to_string(index=False))
    print(f"\n--- SQL ---\n{answer.sql}")


if __name__ == "__main__":
    main()
