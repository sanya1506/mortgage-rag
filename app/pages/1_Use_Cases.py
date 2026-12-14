"""Use cases: clause lookup, RESPA summary, appraisal comparison, balloon flags, classification, summary sheet."""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st
from common import get_service, session_id, show_citation

from mortgage_rag.usecases.balloon import flag_balloon_loans, rows_to_csv
from mortgage_rag.usecases.classify import classify_portfolio
from mortgage_rag.usecases.clause import clause_lookup
from mortgage_rag.usecases.compare import compare_appraisal_vs_sale
from mortgage_rag.usecases.respa_summary import summarize_respa
from mortgage_rag.usecases.summary_sheet import build_summary_sheet

st.set_page_config(page_title="Use cases", layout="wide")
st.title("Loan file analysis")
svc = get_service()
files = svc.store.list_loan_files()
if not files:
    st.info("No indexed loan files yet - ingest documents first.")
    st.stop()

tabs = st.tabs(
    [
        "Clause lookup",
        "RESPA summary",
        "Appraisal vs sale",
        "Balloon flags",
        "Classification",
        "Summary sheet",
    ]
)

with tabs[0]:
    lf = st.selectbox("Loan file", files, key="clause_lf")
    q = st.text_input("Clause question", "What is the prepayment penalty clause in this loan agreement?")
    if st.button("Look up clause"):
        r = clause_lookup(svc, q, loan_file_id=lf, session_id=session_id())
        (st.warning if r.no_answer else st.success)(r.answer)
        for i, c in enumerate(r.citations, 1):
            show_citation(c, i)

with tabs[1]:
    chosen = st.multiselect("Loan files (empty = all)", files, key="respa_lf")
    if st.button("Summarize RESPA disclosures"):
        with st.spinner("Map-reduce summarisation..."):
            rep = summarize_respa(svc, chosen or None)
        st.markdown(rep.to_markdown())
        st.download_button("Download Markdown", rep.to_markdown(), "respa_summary.md")

with tabs[2]:
    lf = st.selectbox("Loan file", files, key="cmp_lf")
    if st.button("Compare"):
        cmp = compare_appraisal_vs_sale(svc, lf)
        st.markdown(cmp.to_markdown())
        for f in (cmp.appraised, cmp.sale):
            if f.citation:
                show_citation(f.citation, 1)

with tabs[3]:
    if st.button("Scan all loan files for balloon provisions"):
        rows = flag_balloon_loans(svc)
        df = pd.DataFrame([asdict(r) for r in rows])
        st.dataframe(
            df[
                [
                    "loan_file_id",
                    "flagged",
                    "balloon_amount",
                    "due_date",
                    "filename",
                    "page_number",
                    "citation_verified",
                    "evidence",
                ]
            ],
            use_container_width=True,
        )
        st.metric("Loans with balloon provisions", int(df["flagged"].sum()))
        st.download_button("Download CSV", rows_to_csv(rows), "balloon_flags.csv", "text/csv")

with tabs[4]:
    if st.button("Classify portfolio"):
        out = classify_portfolio(svc)
        df = pd.DataFrame(
            [
                {
                    "loan_file_id": c.loan_file_id,
                    "mortgage_type": c.mortgage_type.label,
                    "loan_status": c.loan_status.label,
                    "risk_tier": c.risk_tier.label,
                    "risk_reasons": "; ".join(c.risk_tier.reasons),
                    "type_source": f"{c.mortgage_type.citation.filename} p.{c.mortgage_type.citation.page_number}"
                    if c.mortgage_type.citation
                    else "-",
                    "status_source": f"{c.loan_status.citation.filename} p.{c.loan_status.citation.page_number}"
                    if c.loan_status.citation
                    else "-",
                }
                for c in out
            ]
        )
        st.dataframe(df, use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False), "classification.csv", "text/csv")

with tabs[5]:
    lf = st.selectbox("Loan file", files, key="sheet_lf")
    if st.button("Generate summary sheet"):
        sheet = build_summary_sheet(svc, lf)
        md = sheet.to_markdown()
        st.markdown(md)
        pdf_path = sheet.to_pdf(Path(tempfile.mkdtemp()) / f"{lf}_summary.pdf")
        c1, c2 = st.columns(2)
        c1.download_button("Download Markdown", md, f"{lf}_summary.md")
        c2.download_button("Download PDF", pdf_path.read_bytes(), f"{lf}_summary.pdf", "application/pdf")
