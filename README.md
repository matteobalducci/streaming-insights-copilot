# 🎧 Streaming Insights Copilot

[![CI](https://github.com/matteobalducci/streaming-insights-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/matteobalducci/streaming-insights-copilot/actions/workflows/ci.yml)

**Ask questions about streaming data in plain English — an LLM writes the SQL, a safety layer vets it, and you get the answer as a table and a chart.** Plus a predictive model that flags streams a user is about to skip.

This is the **AI + ML layer on top of** the warehouse I built in [music-streaming-analytics](https://github.com/matteobalducci/music-streaming-analytics): same star-schema streaming data, now with a natural-language interface and a skip-prediction model — the two things streaming data teams are investing in for 2026.

```
"What is the skip rate by discovery source?"
        │
        ▼
   Claude (text-to-SQL)  →  guardrails (read-only, table allow-list, LIMIT)
        │
        ▼
   DuckDB (local sample)  ·or·  BigQuery (production)
        │
        ▼
   table + chart + the SQL it ran
```

---

## ▶️ Run it in 30 seconds (no cloud, no BigQuery)

It runs on the committed 100k-row sample via an in-process **DuckDB** backend, so `git clone` → run:

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...        # or: ant auth login

make app                                   # Streamlit UI at localhost:8501
# or one-shot from the CLI:
make ask Q="which genres have the highest completion rate?"
```

Point it at the real warehouse instead:

```bash
export COPILOT_BACKEND=bigquery GOOGLE_CLOUD_PROJECT=your-project
make ask Q="compare subscribers vs free users by streams per user"
```

---

## 🧠 Two capabilities

### 1. Text-to-SQL Copilot (`copilot/`)
- **[`llm.py`](copilot/llm.py)** — Claude turns a question into SQL, using the star-schema description as a cached system prompt and **structured outputs** (`{sql, explanation}`) so there's nothing to scrape.
- **[`guardrails.py`](copilot/guardrails.py)** — the part that makes text-to-SQL *safe*: parses every query into a real AST with **sqlglot** (not regexes) and enforces single-statement, SELECT-only, a table **allow-list** scoped to our own project/dataset (CTEs recognized), and a block on table-valued or unrecognized function calls — so a query can't read local files or the network (`read_csv_auto('/etc/passwd')`), leak engine/session metadata (`version()`, `current_database()`), or reach a same-named table in someone else's BigQuery project. Every generated query passes through this before it touches a backend.
- **[`backends.py`](copilot/backends.py)** — DuckDB (local, zero-setup) or BigQuery (production), same interface.
- **[`engine.py`](copilot/engine.py)** — orchestrates NL → SQL → validate → run. The SQL generator is **injected**, so the whole path is testable without an API key.

### 2. Skip-prediction model (`models/`)
A `HistGradientBoostingClassifier` predicting **"will this stream be skipped?"** — the ML backbone of a recommender. Balanced for class imbalance, evaluated honestly (ROC-AUC ≈ 0.63, ~55% skip recall), with permutation importance confirming **stream source** as the dominant signal (0.11) and device type second. Details → [`models/README.md`](models/README.md).

---

## ✅ Tested & CI-checked

The guardrails and the DuckDB execution path run in CI on every push (a stubbed
SQL generator means **no API key is needed** to test), plus a training smoke-test.

```bash
make test        # 53 tests: guardrails + end-to-end execution
```

---

## 🛠️ Why this stack (for streaming-industry roles)

Streaming data teams cluster around two stacks — and this project targets the one that matches my toolkit:

| | Stack | Who uses it |
|---|---|---|
| **This project** | **BigQuery · dbt · Looker Studio · Python** | **Spotify** runs on exactly this — BigQuery warehouse, dbt transforms, Looker Studio dashboards |
| Alternative | S3 + Iceberg · Trino · Spark · Metaflow | Netflix-style lakehouse |

The LLM layer (Claude API) and the predictive model (scikit-learn) are the parts every streaming data team is actively building out. This project demonstrates both, end-to-end, on a realistic streaming dataset.

**Author:** Matteo Balducci — Data Analyst · [LinkedIn](https://www.linkedin.com/in/matteo-balducci/) · [GitHub](https://github.com/matteobalducci)
