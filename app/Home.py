"""Ask: grounded Q&A over the loan files, with verified citations and page previews."""

from __future__ import annotations

import streamlit as st
from common import get_service, session_id, show_citation

from mortgage_rag.vectorstore.base import SearchFilter

st.set_page_config(page_title="Mortgage Document Q&A", page_icon="🏠", layout="wide")
st.title("Mortgage Document Q&A")
st.caption(
    "Answers come only from the uploaded documents, with page-level citations. "
    "If the evidence is insufficient, the assistant says so."
)

svc = get_service()
with st.sidebar:
    st.subheader("Scope")
    loan_files = st.multiselect("Loan files", svc.store.list_loan_files())
    doc_types = st.multiselect(
        "Document types", ["loan_agreement", "respa", "appraisal", "title_insurance", "other"]
    )
    st.caption(
        f"Model: {svc.model_name} | reranker: {svc.reranker.name} | min score {svc.s.resolved_min_score:.2f}"
    )

question = st.text_input(
    "Question", placeholder="What is the prepayment penalty clause in the loan agreement for LF-1002?"
)
if st.button("Ask", type="primary") and question.strip():
    flt = SearchFilter(loan_file_ids=tuple(loan_files), document_types=tuple(doc_types))
    with st.spinner("Retrieving, reranking and verifying citations..."):
        st.session_state["last"] = svc.ask(
            question, flt=None if flt.is_empty() else flt, session_id=session_id()
        )

r = st.session_state.get("last")
if r is not None:
    (st.warning if r.no_answer else st.success)(r.answer)
    cols = st.columns(4)
    cols[0].metric("Retrieval confidence", f"{r.confidence:.2f}")
    cols[1].metric(
        "Citations verified", f"{sum(c.citation_verified for c in r.citations)}/{len(r.citations)}"
    )
    cols[2].metric("Latency", f"{r.latency.total_ms:.0f} ms")
    cols[3].metric("Tokens", r.tokens.prompt_tokens + r.tokens.completion_tokens)
    if r.no_answer_reason:
        st.caption(f"Reason: {r.no_answer_reason}")
    for i, c in enumerate(r.citations, start=1):
        show_citation(c, i)
    st.divider()
    st.write("Was this answer helpful?")
    comment = st.text_input("Comment (optional)", key=f"comment-{r.query_id}")
    up, down, _ = st.columns([1, 1, 6])
    if up.button("👍", key=f"up-{r.query_id}"):
        svc.feedback(r.query_id, 1, comment or None)
        st.toast("Thanks for the feedback")
    if down.button("👎", key=f"down-{r.query_id}"):
        svc.feedback(r.query_id, -1, comment or None)
        st.toast("Feedback recorded for review")
    st.caption(f"query_id: {r.query_id}")
