"""OCR review queue: documents below the OCR confidence thresholds wait here instead of being indexed."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from common import get_pipeline, get_service, page_png

st.set_page_config(page_title="Review queue", layout="wide")
st.title("Review queue")
svc, pipe = get_service(), get_pipeline()
st.caption(
    "Thresholds for OCR engine {}: OCR_MIN_PAGE_CONF={:.2f}, OCR_MIN_DOC_CONF={:.2f}".format(
        pipe.ocr.name, *svc.s.ocr_gate(pipe.ocr.name)
    )
)
reviewer = st.text_input("Reviewer", "reviewer")

items = svc.store.list_review_queue()
if not items:
    st.success("Nothing to review.")
for item in items:
    with st.container(border=True):
        conf = item["ocr_doc_confidence"]
        st.subheader(f"{item['filename']} ({item['loan_file_id']})")
        st.write(f"Document OCR confidence: {conf if conf is not None else 'n/a'}")
        for reason in item["reasons"]:
            st.markdown(f"- {reason}")
        rec = svc.store.get_document(item["document_id"])
        if rec and rec.path and Path(rec.path).exists():
            with st.expander("Preview page 1"):
                st.image(page_png(rec.path, 1))
        a, r, _ = st.columns([1, 1, 5])
        if a.button("Approve (index anyway)", key=f"a{item['id']}"):
            rep = pipe.approve_review(item["id"], reviewer)
            st.success(f"Indexed {rep.chunks} chunks")
            st.rerun()
        if r.button("Reject", key=f"r{item['id']}"):
            pipe.reject_review(item["id"], reviewer)
            st.rerun()

with st.expander("Resolved items"):
    for item in svc.store.list_review_queue(include_resolved=True):
        if item["resolved_at"]:
            st.write(
                f"{item['filename']}: {item['resolution']} by {item['reviewer']} at {item['resolved_at']}"
            )
