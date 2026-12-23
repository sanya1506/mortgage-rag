"""Upload and ingest PDFs into a loan file; see document statuses."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from common import get_pipeline, get_service, upload_box

st.set_page_config(page_title="Ingest", layout="wide")
st.title("Ingest documents")
svc, pipe = get_service(), get_pipeline()
st.caption(
    f"PDFs with a text layer are read directly; scans and photos go through OCR ({pipe.ocr.name}). "
    "Pages whose OCR confidence is below the threshold go to the Review Queue instead of being indexed."
)
upload_box(expanded=True)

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
                    "searchable": d.status == "indexed",
                }
                for d in docs
            ]
        ),
        use_container_width=True,
    )
