"""Streaming Insights Copilot — a Streamlit chat UI over the streaming warehouse.

Ask a question in plain English; Claude writes the SQL, the guardrails vet it,
the backend runs it, and you get a table + a chart. Runs on the local DuckDB
sample out of the box (set COPILOT_BACKEND=bigquery for production).

    streamlit run app/copilot_app.py
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from copilot import Copilot, UnsafeQueryError  # noqa: E402

st.set_page_config(page_title="Streaming Insights Copilot", page_icon="🎧", layout="wide")
st.title("🎧 Streaming Insights Copilot")
st.caption("Ask questions about the streaming data in plain English — Claude writes the SQL, runs it, and charts the answer.")

EXAMPLES = [
    "What is the skip rate by discovery source?",
    "Which genres have the highest completion rate?",
    "How do monthly streams change across the year?",
    "Compare subscribers vs free users by streams per user.",
    "Which platform has the lowest skip rate?",
]


@st.cache_resource
def get_copilot():
    return Copilot()


with st.sidebar:
    st.subheader("Try an example")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["question"] = ex
    st.divider()
    st.caption(f"Backend: `{os.environ.get('COPILOT_BACKEND', 'duckdb')}`  ·  Model: `{os.environ.get('COPILOT_MODEL', 'claude-opus-4-8')}`")

question = st.text_input("Your question", value=st.session_state.get("question", EXAMPLES[0]))

if st.button("Ask", type="primary") or st.session_state.get("question"):
    st.session_state.pop("question", None)
    try:
        with st.spinner("Thinking…"):
            answer = get_copilot().ask(question)
        st.markdown(f"**{answer.explanation}**")
        st.dataframe(answer.rows, use_container_width=True)

        # Auto-chart when the shape is chart-friendly (one label column + numbers).
        df = answer.rows
        if len(df.columns) >= 2 and len(df) <= 50:
            label, *value_cols = df.columns
            numeric = [c for c in value_cols if str(df[c].dtype).startswith(("int", "float"))]
            if numeric:
                st.bar_chart(df.set_index(label)[numeric])

        with st.expander("Show generated SQL"):
            st.code(answer.sql, language="sql")
    except UnsafeQueryError as e:
        st.error(f"Blocked an unsafe query: {e}")
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not answer that: {e}")
