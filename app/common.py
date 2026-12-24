"""Shared Streamlit helpers: cached services and page previews."""

from __future__ import annotations

import re
import sys
import uuid
from pathlib import Path

import pymupdf
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mortgage_rag.config import get_settings
from mortgage_rag.ingestion.convert import SUPPORTED_EXT, UPLOAD_TYPES
from mortgage_rag.ingestion.pipeline import IngestionPipeline
from mortgage_rag.service import RAGService
from mortgage_rag.store import Store


@st.cache_resource(show_spinner="Loading the search index and models (first load can take ~30 s)...")
def _load_service() -> RAGService:
    s = get_settings()
    return RAGService(s, store=Store(s.db_path))


def get_service() -> RAGService:
    """The cached service, or a clear on-page error (instead of a blank page) when it cannot load."""
    try:
        return _load_service()
    except Exception as exc:  # missing provider package / API key / unreadable index
        s = get_settings()
        st.error(
            f"The assistant could not start: {type(exc).__name__}: {exc}\n\n"
            f"Configured providers: LLM `{s.llm_provider}`, embeddings `{s.embedding_provider}`, "
            f"reranker `{s.reranker}`. The default providers (OpenAI + Cohere) need their packages "
            "(`pip install -e .[openai,cohere]`) and API keys in the environment. To try the app without keys, "
            "start it with `scripts\\run_app_offline.ps1`."
        )
        st.stop()
        raise  # unreachable: st.stop() ends the script run


def require_index(svc: RAGService) -> list[str]:
    """Indexed loan files; when the index is empty, offer an upload box and stop."""
    files = svc.store.list_loan_files()
    if not files:
        st.warning(
            f"No indexed documents in `{svc.s.data_dir}` yet. I only answer from documents added to "
            "this workspace, so add some below (or run `python -m mortgage_rag.cli ingest data/corpus` "
            "for the sample loan files)."
        )
        upload_box(expanded=True)
        st.stop()
    return files


def _safe_loan_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", raw.strip()).strip("-")
    return cleaned[:64].upper()


def ingest_uploads(uploads, loan_file_id: str) -> list:
    """Save uploads under DATA_DIR/../uploads/<loan file> and ingest them.

    One status line per file is kept in ``st.session_state["upload_log"]`` so it survives reruns
    (asking a question must not make the upload look lost)."""
    svc, pipe = get_service(), get_pipeline()
    lf = _safe_loan_id(loan_file_id) or "MY-DOCS"
    target = svc.s.data_dir.parent / "uploads" / lf
    target.mkdir(parents=True, exist_ok=True)
    log = st.session_state.setdefault("upload_log", [])
    reports = []
    for up in uploads:
        name = Path(up.name).name
        data = up.getvalue()
        if len(data) > svc.s.max_upload_mb * 1024 * 1024:
            log.append(("error", f"{name}: larger than MAX_UPLOAD_MB={svc.s.max_upload_mb}; not added."))
            continue
        if Path(name).suffix.lower() not in SUPPORTED_EXT:
            log.append(("error", f"{name}: unsupported type. Supported: {', '.join(UPLOAD_TYPES)}."))
            continue
        path = target / name
        path.write_bytes(data)
        with st.spinner(f"Reading {name} (scanned pages are OCR'd, which takes a few seconds per page)..."):
            rep = pipe.ingest_file(path, lf)
        reports.append(rep)
        where = f"loan file {rep.loan_file_id}"
        if rep.skipped and rep.status == "indexed":
            log.append(("info", f"{name}: already added ({where}) - no need to upload it again."))
        elif rep.status == "indexed":
            log.append(("success", f"{name}: added to {where} - {rep.pages} page(s), {rep.chunks} passages."))
        elif rep.status == "needs_review":
            log.append(
                (
                    "warning",
                    f"{name}: saved but NOT searchable yet - the text could not be read reliably "
                    f"({'; '.join(rep.reasons)}). A reviewer can approve it on the Review Queue page, "
                    "or upload a clearer copy.",
                )
            )
        else:
            log.append(("error", f"{name}: could not be added ({rep.status}): {'; '.join(rep.reasons)}"))
    return reports


def show_upload_log() -> None:
    for level, msg in st.session_state.get("upload_log", [])[-8:]:
        getattr(st, level)(msg)


def upload_box(expanded: bool = False) -> None:
    """Upload-and-ingest widget, used on the Ask page and the Ingest page.

    After a successful upload the Ask page is scoped to that loan file (``pending_scope``) until the user
    changes it, so follow-up questions go to the document just added."""
    with st.expander("Add your own documents", expanded=expanded):
        with st.form("upload_form", clear_on_submit=True):
            files = st.file_uploader(
                f"PDF, Word, text or image files (max {get_settings().max_upload_mb} MB each)",
                type=UPLOAD_TYPES,
                accept_multiple_files=True,
            )
            lf = st.text_input(
                "Loan file id (groups documents; used to scope questions)",
                value="MY-DOCS",
                help="Questions are limited to this loan file after the upload; switch in the sidebar.",
            )
            go = st.form_submit_button("Add documents", type="primary")
        if go:
            if not files:
                st.warning("Choose at least one file first.")
            else:
                reports = ingest_uploads(files, lf)
                ok = sorted({r.loan_file_id for r in reports if r.status == "indexed"})
                if ok:
                    st.session_state["pending_scope"] = ok
                    st.rerun()
        show_upload_log()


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
