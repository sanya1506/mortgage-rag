"""Shared Streamlit helpers: cached services and page previews."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pymupdf
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mortgage_rag.config import get_settings
from mortgage_rag.ingestion.pipeline import IngestionPipeline
from mortgage_rag.service import RAGService
from mortgage_rag.store import Store


@st.cache_resource(show_spinner="Loading RAG service...")
def get_service() -> RAGService:
    s = get_settings()
    return RAGService(s, store=Store(s.db_path))


@st.cache_resource(show_spinner="Loading ingestion pipeline...")
def get_pipeline() -> IngestionPipeline:
    svc = get_service()
    return IngestionPipeline(svc.s, store=svc.store, vectors=svc.vectors, embeddings=svc.embeddings)


def session_id() -> str:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())
    return st.session_state["session_id"]


def document_path(document_id: str) -> Path | None:
    rec = get_service().store.get_document(document_id)
    return Path(rec.path) if rec and rec.path and Path(rec.path).exists() else None


@st.cache_data(show_spinner=False, max_entries=64)
def page_png(path: str, page_number: int, quote: str = "", zoom: float = 1.4) -> bytes:
    """Render a PDF page, highlighting the supporting quote when found."""
    with pymupdf.open(path) as doc:
        page = doc[page_number - 1]
        if quote:
            words = " ".join(quote.split())
            hits = page.search_for(words[:120]) or page.search_for(words[:60])
            for rect in hits:
                page.add_highlight_annot(rect)
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")


def show_citation(c, idx: int) -> None:
    badge = "verified" if c.citation_verified else "UNVERIFIED"
    label = f"[{idx}] {c.filename} - p. {c.page_number}" + (
        f" - {c.section_title}" if c.section_title else ""
    )
    with st.expander(f"{label} ({badge})"):
        st.markdown(f"> {c.supporting_quote}")
        st.caption(
            f"quote match {c.quote_match_score:.0f} | entailed: {c.entailed} | retrieved: {c.retrieved}"
            + (f" | issues: {'; '.join(c.failure_reasons)}" if c.failure_reasons else "")
        )
        path = document_path(c.document_id)
        if path:
            st.image(
                page_png(str(path), c.page_number, c.supporting_quote),
                caption=f"{c.filename}, page {c.page_number}",
            )
