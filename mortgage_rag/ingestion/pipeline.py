"""End-to-end ingestion: load -> OCR -> clean -> quality gate -> chunk -> validate -> embed -> index."""

from __future__ import annotations

import hashlib
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.embeddings import Embeddings

from mortgage_rag.config import Settings, get_settings
from mortgage_rag.embeddings import get_embeddings
from mortgage_rag.ingestion.chunking import Chunk, SectionAwareChunker
from mortgage_rag.ingestion.convert import SUPPORTED_EXT, to_pdf
from mortgage_rag.ingestion.doctype import detect_document_type
from mortgage_rag.ingestion.loader import PageText, load_pdf
from mortgage_rag.ingestion.ocr import OCREngine, get_ocr_engine
from mortgage_rag.ingestion.quality_gate import evaluate_quality
from mortgage_rag.observability.logs import get_logger
from mortgage_rag.observability.pii import harvest_names
from mortgage_rag.schemas.metadata import DocumentType, MetadataValidationError
from mortgage_rag.store import DocumentRecord, Store, utcnow
from mortgage_rag.vectorstore.base import VectorRepository, get_vector_repository

log = get_logger("mortgage_rag.ingestion")

STATUS_INDEXED = "indexed"
STATUS_REVIEW = "needs_review"
STATUS_REJECTED = "rejected"
STATUS_FAILED = "failed"


@dataclass
class IngestReport:
    document_id: str
    filename: str
    loan_file_id: str
    status: str
    pages: int = 0
    chunks: int = 0
    reasons: list[str] = field(default_factory=list)
    seconds: float = 0.0
    skipped: bool = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: Store | None = None,
        vectors: VectorRepository | None = None,
        embeddings: Embeddings | None = None,
        ocr: OCREngine | None = None,
    ) -> None:
        self.s = settings or get_settings()
        self.store = store or Store(self.s.db_path)
        self.vectors = vectors or get_vector_repository(self.s)
        self.embeddings = embeddings or get_embeddings(self.s)
        self.ocr = ocr or get_ocr_engine(self.s)
        self.chunker = SectionAwareChunker(self.s.chunk_size, self.s.chunk_overlap)
        self.embedding_model = self.s.resolved_embedding_model

    # ------------------------------------------------------------------ public
    def ingest_path(
        self, path: Path, loan_file_id: str | None = None, force: bool = False
    ) -> list[IngestReport]:
        path = Path(path)
        if path.is_file():
            files = [path]
        else:
            all_files = [f for f in path.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED_EXT]
            generated = {f.with_name(f.name + ".pdf") for f in all_files if f.suffix.lower() != ".pdf"}
            files = sorted(f for f in all_files if f not in generated)  # skip our own converted copies
        return [self.ingest_file(f, loan_file_id or f.parent.name, force=force) for f in files]

    def ingest_file(
        self,
        path: Path,
        loan_file_id: str,
        *,
        document_type: DocumentType | None = None,
        force: bool = False,
    ) -> IngestReport:
        t0 = time.perf_counter()
        path = Path(path)
        sha = sha256_file(path)
        existing = self.store.find_document_by_sha(sha, self.embedding_model)
        if existing and not force:
            return IngestReport(
                existing.document_id,
                path.name,
                existing.loan_file_id,
                existing.status,
                existing.page_count,
                0,
                existing.flag_reasons,
                0.0,
                skipped=True,
            )
        document_id = existing.document_id if existing else str(uuid.uuid4())
        if existing:
            self._remove_index(document_id)
        try:
            pdf_path = to_pdf(path)
        except Exception as exc:  # unsupported type / unreadable Word, image or text file
            return self._fail(document_id, path, loan_file_id, sha, f"could not read file: {exc}", t0)
        try:
            pages = load_pdf(
                pdf_path, self.ocr, self.s.native_text_min_chars, table_extractor=self.s.table_extractor
            )
        except Exception as exc:  # corrupt / encrypted PDFs
            return self._fail(document_id, path, loan_file_id, sha, f"failed to parse PDF: {exc}", t0)
        if not any(p.text.strip() for p in pages) and self.ocr.name == "none":
            gate_note = "no text layer and no OCR engine available (install rapidocr-onnxruntime)"
        else:
            gate_note = None
        dtype = document_type or detect_document_type(path.name, pages[0].text if pages else "")
        gate = evaluate_quality(pages, self.s.ocr_min_page_conf, self.s.ocr_min_doc_conf)
        if gate_note:
            gate.reasons.insert(0, gate_note)
        rec = DocumentRecord(
            document_id,
            loan_file_id,
            path.name,
            str(pdf_path.resolve()),
            dtype.value,
            sha,
            len(pages),
            STATUS_REVIEW,
            gate.doc_confidence,
            gate.reasons,
            utcnow().isoformat(),
            self.embedding_model,
        )
        self.store.upsert_document(rec)
        self.store.upsert_pages(
            document_id, [(p.page_number, p.source_type.value, p.ocr_confidence, len(p.text)) for p in pages]
        )
        if not gate.passed:
            self.store.enqueue_review(document_id, gate.reasons)
            log.warning(
                "document flagged for review",
                extra={
                    "data": {
                        "event": "ocr_quality_gate",
                        "document_id": document_id,
                        "filename": path.name,
                        "loan_file_id": loan_file_id,
                        "doc_confidence": gate.doc_confidence,
                        "reasons": gate.reasons,
                    }
                },
            )
            return IngestReport(
                document_id,
                path.name,
                loan_file_id,
                STATUS_REVIEW,
                len(pages),
                0,
                gate.reasons,
                time.perf_counter() - t0,
            )
        return self._index(rec, pages, t0)

    def approve_review(self, review_id: int, reviewer: str | None = None) -> IngestReport:
        """Reviewer override: index a flagged document anyway (its OCR confidence stays in metadata)."""
        document_id = self.store.resolve_review(review_id, "approved", reviewer)
        rec = self.store.get_document(document_id)
        assert rec is not None and rec.path
        pages = load_pdf(
            Path(rec.path), self.ocr, self.s.native_text_min_chars, table_extractor=self.s.table_extractor
        )
        log.info(
            "review approved",
            extra={"data": {"event": "review_approved", "document_id": document_id, "reviewer": reviewer}},
        )
        return self._index(rec, pages, time.perf_counter())

    def reject_review(self, review_id: int, reviewer: str | None = None) -> None:
        document_id = self.store.resolve_review(review_id, "rejected", reviewer)
        self.store.set_document_status(document_id, STATUS_REJECTED)
        log.info(
            "review rejected",
            extra={"data": {"event": "review_rejected", "document_id": document_id, "reviewer": reviewer}},
        )

    # ---------------------------------------------------------------- internal
    def _index(self, rec: DocumentRecord, pages: list[PageText], t0: float) -> IngestReport:
        try:
            chunks = self.chunker.chunk_document(
                pages,
                document_id=uuid.UUID(rec.document_id),
                loan_file_id=rec.loan_file_id,
                filename=rec.filename,
                document_type=DocumentType(rec.document_type),
                upload_timestamp=utcnow(),
                embedding_model=self.embedding_model,
            )
        except MetadataValidationError as exc:
            return self._fail(
                rec.document_id,
                Path(rec.filename),
                rec.loan_file_id,
                rec.sha256,
                f"invalid chunk metadata: {exc}",
                t0,
            )
        if not chunks:
            return self._fail(
                rec.document_id, Path(rec.filename), rec.loan_file_id, rec.sha256, "no chunks produced", t0
            )
        self._write(chunks)
        names = set().union(*(harvest_names(p.text) for p in pages))
        if names:
            self.store.add_pii_terms((n, "name") for n in names)
        self.store.set_document_status(rec.document_id, STATUS_INDEXED)
        dt = time.perf_counter() - t0
        log.info(
            "document indexed",
            extra={
                "data": {
                    "event": "indexed",
                    "document_id": rec.document_id,
                    "filename": rec.filename,
                    "pages": len(pages),
                    "chunks": len(chunks),
                    "seconds": round(dt, 3),
                }
            },
        )
        return IngestReport(
            rec.document_id, rec.filename, rec.loan_file_id, STATUS_INDEXED, len(pages), len(chunks), [], dt
        )

    def _write(self, chunks: list[Chunk]) -> None:
        vecs = self.embeddings.embed_documents([c.index_text() for c in chunks])
        self.store.add_chunks((c.text, c.metadata) for c in chunks)
        self.vectors.upsert([c.metadata.chunk_id for c in chunks], vecs, [c.metadata for c in chunks])

    def _remove_index(self, document_id: str) -> None:
        self.store.delete_chunks(document_id)
        self.vectors.delete_document(document_id)

    def _fail(
        self, document_id: str, path: Path, loan_file_id: str, sha: str, reason: str, t0: float
    ) -> IngestReport:
        self.store.upsert_document(
            DocumentRecord(
                document_id,
                loan_file_id,
                path.name,
                str(path),
                DocumentType.OTHER.value,
                sha,
                0,
                STATUS_FAILED,
                None,
                [reason],
                utcnow().isoformat(),
                self.embedding_model,
            )
        )
        log.error(
            "ingestion failed",
            extra={
                "data": {
                    "event": "ingest_failed",
                    "document_id": document_id,
                    "filename": path.name,
                    "reason": reason,
                }
            },
        )
        return IngestReport(
            document_id, path.name, loan_file_id, STATUS_FAILED, 0, 0, [reason], time.perf_counter() - t0
        )
