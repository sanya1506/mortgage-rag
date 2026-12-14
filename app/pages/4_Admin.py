"""Admin: review low-confidence, no-answer and thumbs-down queries (logs are PII-redacted)."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from common import get_service

st.set_page_config(page_title="Admin", layout="wide")
st.title("Query review")
svc = get_service()

c1, c2, c3, c4 = st.columns(4)
no_answer = c1.checkbox("No-answer", value=True)
low = c2.checkbox("Low confidence", value=True)
down = c3.checkbox("Thumbs down", value=True)
threshold = c4.number_input("Low-confidence below", 0.0, 1.0, value=max(svc.s.resolved_min_score + 0.1, 0.5))
if st.button(f"Purge logs older than {svc.s.log_retention_days} days"):
    st.info(f"Removed {svc.store.purge_older_than(svc.s.log_retention_days)} queries")

rows = (
    svc.store.list_queries(
        no_answer=True if no_answer else None,
        max_confidence=threshold if low else None,
        thumbs_down=down,
        limit=500,
    )
    if (no_answer or low or down)
    else svc.store.list_queries(limit=500)
)
st.write(f"{len(rows)} queries")
if rows:
    df = pd.DataFrame(
        [
            {
                "ts": r["ts"],
                "query_id": r["query_id"],
                "question": r["question"],
                "no_answer": bool(r["no_answer"]),
                "confidence": r["confidence"],
                "rating": r["min_rating"],
                "comments": r["comments"],
                "latency_ms": r["latency_total_ms"],
                "model": r["model"],
            }
            for r in rows
        ]
    )
    st.dataframe(df, use_container_width=True)
    pick = st.selectbox("Inspect query", df["query_id"])
    st.json(next(r["payload"] for r in rows if r["query_id"] == pick))
