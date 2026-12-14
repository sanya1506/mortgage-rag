"""Upload and ingest PDFs into a loan file; see document statuses."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from common import get_pipeline, get_service

st.set_page_config(page_title="Ingest", layout="wide")
st.title("Ingest documents")
svc, pipe = get_service(), get_pipeline()

lf = st.text_input("Loan file id", "LF-2001")
uploads = st.file_uploader("PDF files", type=["pdf"], accept_multiple_files=True)
if st.button("Ingest", type="primary") and uploads and lf.strip():
    target = svc.s.data_dir.parent / "uploads" / lf.strip()
    target.mkdir(parents=True, exist_ok=True)
    for up in uploads:
        path = target / Path(up.name).name
        path.write_bytes(up.getvalue())
        rep = pipe.ingest_file(path, lf.strip())
        msg = f"{rep.filename}: {rep.status} ({rep.pages} pages, {rep.chunks} chunks)"
        if rep.status == "indexed":
            st.success(msg)
        else:
            st.warning(msg + " - " + "; ".join(rep.reasons))

docs = svc.store.list_documents()
st.subheader(f"Documents ({len(docs)})")
if docs:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "loan_file_id": d.loan_file_id,
                    "filename": d.filename,
                    "type": d.document_type,
                    "status": d.status,
                    "pages": d.page_count,
                    "ocr_conf": d.ocr_doc_confidence,
                    "flags": "; ".join(d.flag_reasons),
                }
                for d in docs
            ]
        ),
        use_container_width=True,
    )
