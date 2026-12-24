"""Ask: grounded Q&A over the loan files, with verified citations and page previews."""

from __future__ import annotations

import streamlit as st
from common import get_service, require_index, session_id, show_citation, upload_box

from mortgage_rag.vectorstore.base import SearchFilter

EXAMPLES = [
    "What is the prepayment penalty clause in the loan agreement for LF-1002?",
    "Does the loan agreement for LF-1006 require a balloon payment?",
    "What is the appraised value of the subject property for LF-1004?",
    "What is the borrower's monthly HOA fee for LF-1001?",  # not in the documents -> refusal
]

st.set_page_config(page_title="Mortgage Document Q&A", page_icon="🏠", layout="wide")
st.title("Mortgage Document Q&A")
st.caption(
    "Answers come only from the uploaded documents, with page-level citations. "
    "If the evidence is insufficient, the assistant says so."
)

svc = get_service()
available = require_index(svc)
if "pending_scope" in st.session_state:  # set by a successful upload: focus questions on that loan file
    st.session_state["scope_files"] = [lf for lf in st.session_state.pop("pending_scope") if lf in available]
st.session_state["scope_files"] = [lf for lf in st.session_state.get("scope_files", []) if lf in available]

with st.sidebar:
    st.subheader("Scope")
    loan_files = st.multiselect(
        "Loan files", available, key="scope_files", help="Empty = search every indexed document."
    )
    doc_types = st.multiselect(
        "Document types", ["loan_agreement", "respa", "appraisal", "title_insurance", "other"]
    )
    n_docs = len(svc.store.list_documents(status="indexed"))
    st.info(
        f"Knowledge base: {n_docs} indexed documents in {len(available)} loan files. "
        "Answers come only from these; add more below the question box."
    )
    st.caption(
        f"Model: {svc.model_name} | reranker: {svc.reranker.name} | min score {svc.s.resolved_min_score:.2f}"
    )

if loan_files:
    docs = [
        d.filename for lf in loan_files for d in svc.store.list_documents(status="indexed", loan_file_id=lf)
    ]
    shown = ", ".join(docs[:4]) + (f" and {len(docs) - 4} more" if len(docs) > 4 else "")
    left, right = st.columns([5, 1])
    left.info(f"Asking about **{', '.join(loan_files)}**: {shown}. Every question searches only these.")
    right.button(
        "Search all documents",
        use_container_width=True,
        on_click=lambda: st.session_state.update(scope_files=[]),  # runs before widgets are drawn
    )

with st.form("ask_form", clear_on_submit=True):
    question = st.text_input("Question", placeholder="Type a question about the loan files, then press Enter")
    submitted = st.form_submit_button("Ask", type="primary")

upload_box()

st.caption("Or click an example:")
picked = None
for col, example in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
    if col.button(example, key=f"example-{EXAMPLES.index(example)}", use_container_width=True):
        picked = example

to_ask = picked or (question.strip() if submitted else "")
if submitted and not question.strip() and not picked:
    st.warning("Type a question first (the grey text is only a hint), or click one of the examples.")
if to_ask:
    flt = SearchFilter(loan_file_ids=tuple(loan_files), document_types=tuple(doc_types))
    with st.spinner("Retrieving, reranking and verifying citations..."):
        answer = svc.ask(to_ask, flt=None if flt.is_empty() else flt, session_id=session_id())
    st.session_state["last"] = answer
    st.session_state.setdefault("history", []).append(answer)

r = st.session_state.get("last")
if r is not None:
    st.markdown(f"**Question:** {r.question}")
    (st.warning if r.no_answer else st.success)(r.answer)
    cols = st.columns(4)
    cols[0].metric("Retrieval confidence", f"{r.confidence:.2f}")
    cols[1].metric(
        "Citations verified", f"{sum(c.citation_verified for c in r.citations)}/{len(r.citations)}"
    )
    cols[2].metric("Latency", f"{r.latency.total_ms:.0f} ms")
    cols[3].metric("Tokens", r.tokens.prompt_tokens + r.tokens.completion_tokens)
    if r.no_answer and r.scope_note:
        st.info(r.scope_note)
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

earlier = [h for h in st.session_state.get("history", []) if r is None or h.query_id != r.query_id]
if earlier:
    st.subheader("Earlier questions")
    for h in reversed(earlier[-20:]):
        with st.expander(("✗ " if h.no_answer else "✓ ") + h.question):
            (st.warning if h.no_answer else st.success)(h.answer)
            for i, c in enumerate(h.citations, start=1):
                st.caption(f"[{i}] {c.filename} - p. {c.page_number}: {c.supporting_quote[:200]}")
