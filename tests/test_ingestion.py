import uuid
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
import pytest

from mortgage_rag.embeddings import HashEmbeddings, tokenize
from mortgage_rag.ingestion.chunking import SectionAwareChunker
from mortgage_rag.ingestion.cleaning import dehyphenate, find_repeating_lines, normalize_line
from mortgage_rag.ingestion.doctype import detect_document_type
from mortgage_rag.ingestion.loader import PageText, load_pdf, looks_like_heading
from mortgage_rag.ingestion.ocr import NoOCR, OCRResult, get_ocr_engine
from mortgage_rag.ingestion.pipeline import IngestionPipeline
from mortgage_rag.ingestion.quality_gate import evaluate_quality
from mortgage_rag.schemas.metadata import DocumentType, SourceType


class FakeOCR:
    """Deterministic OCR double: returns given text/confidence for every image-only page."""

    name = "fake"

    def __init__(
        self, conf: float, text: str = "APPRAISAL ADDENDUM\nSubject property value comments"
    ) -> None:
        self.conf, self.text = conf, text

    def ocr_png(self, png: bytes) -> OCRResult:
        assert png.startswith(b"\x89PNG")
        return OCRResult(self.text, self.conf, self.name)


def test_cleaning_helpers():
    assert normalize_line("  ﬁnal  payment’s  ") == "final payment's"
    assert dehyphenate(["prepay-", "ment due", "X-", "Ray"]) == ["prepayment due", "X-", "Ray"]
    pages = [["Footer Page 1", "a"], ["Footer Page 2", "b"], ["Footer Page 3", "c"]]
    assert find_repeating_lines(pages) == {"footer page #"}
    assert find_repeating_lines(pages[:2]) == set()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("11. BORROWER'S RIGHT TO PREPAY", True),
        ("SCHEDULE B, PART II - EXCEPTIONS", True),
        ("SERVICING DISCLOSURE STATEMENT", True),
        ("Borrower shall pay the amount,", False),
        ("$1,000", False),
    ],
)
def test_heading_detection(text, expected):
    assert looks_like_heading(text) is expected


def test_doctype_detection():
    assert detect_document_type("LF-1_respa_disclosures.pdf") is DocumentType.RESPA
    assert detect_document_type("x.pdf", "UNIFORM RESIDENTIAL APPRAISAL REPORT") is DocumentType.APPRAISAL
    assert detect_document_type("LF_title_commitment.pdf") is DocumentType.TITLE_INSURANCE
    assert detect_document_type("note.pdf", "PROMISSORY NOTE") is DocumentType.LOAN_AGREEMENT
    assert detect_document_type("misc.pdf", "hello") is DocumentType.OTHER


def test_loader_headings_tables_and_footer(corpus_dir):
    pages = load_pdf(corpus_dir / "LF-1002" / "LF-1002_loan_agreement.pdf")
    titles = [t for p in pages for _, t in p.headings]
    assert any("PREPAYMENT PENALTY" in t for t in titles)
    assert all("Page " not in p.text.splitlines()[-1] for p in pages)  # footers stripped
    table_pages = [p for p in pages if p.n_tables]
    assert table_pages and "| No. | Payment | Principal | Interest | Balance |" in table_pages[0].text
    assert "| 1 | $4,185.40 |" in table_pages[0].text
    no_tables = load_pdf(corpus_dir / "LF-1002" / "LF-1002_loan_agreement.pdf", table_extractor="none")
    assert not any(p.n_tables for p in no_tables)
    for p in pages:
        for off, title in p.headings:
            assert p.text[off : off + len(title)] == title


def test_loader_image_only_page_uses_ocr(corpus_dir):
    scan = corpus_dir / "LF-1003" / "LF-1003_appraisal_addendum_scan.pdf"
    p = load_pdf(scan, FakeOCR(0.42))[0]
    assert p.source_type is SourceType.OCR and p.ocr_confidence == 0.42
    assert p.headings and p.headings[0][1] == "APPRAISAL ADDENDUM"
    none = load_pdf(scan)[0]
    assert none.ocr_confidence == 0.0 and none.ocr_note


def _page(n, src=SourceType.NATIVE_TEXT, conf=None, text="x" * 50):
    return PageText(n, text, src, conf)


def test_quality_gate():
    assert evaluate_quality([_page(1)], 0.7, 0.8).passed
    assert not evaluate_quality([], 0.7, 0.8).passed
    assert not evaluate_quality([_page(1, text=" ")], 0.7, 0.8).passed
    ok = evaluate_quality([_page(1), _page(2, SourceType.OCR, 0.95)], 0.7, 0.8)
    assert ok.passed and ok.doc_confidence == 0.95 and ok.ocr_pages == 1
    bad_page = evaluate_quality([_page(1, SourceType.OCR, 0.95), _page(2, SourceType.OCR, 0.65)], 0.7, 0.8)
    assert (
        not bad_page.passed
        and any("page 2" in r for r in bad_page.reasons)
        and bad_page.doc_confidence == 0.8
    )
    bad_doc = evaluate_quality([_page(1, SourceType.OCR, 0.72)], 0.7, 0.8)
    assert not bad_doc.passed and "OCR_MIN_DOC_CONF" in bad_doc.reasons[0]


def test_chunker_respects_sections_and_offsets(corpus_dir):
    pages = load_pdf(corpus_dir / "LF-1006" / "LF-1006_loan_agreement.pdf")
    did = uuid.uuid4()
    chunks = SectionAwareChunker(400, 50).chunk_document(
        pages,
        document_id=did,
        loan_file_id="LF-1006",
        filename="f.pdf",
        document_type=DocumentType.LOAN_AGREEMENT,
        upload_timestamp=datetime.now(UTC),
        embedding_model="m",
    )
    ids = [c.metadata.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        m = c.metadata
        assert pages[m.page_number - 1].text[m.char_start : m.char_end] == c.text
        assert len(c.text) <= 400
    balloon = [c for c in chunks if c.metadata.section_title == "12. BALLOON PAYMENT"]
    assert balloon and all("balloon payment" in c.index_text().lower() for c in balloon)
    # sections are not merged: no chunk contains two numbered section headings
    for c in chunks:
        assert sum(1 for _, t in pages[c.metadata.page_number - 1].headings if t in c.text) <= 1


def test_hash_embeddings_deterministic():
    e = HashEmbeddings(64)
    a, b = e.embed_query("prepayment penalty"), e.embed_documents(["prepayment penalty"])[0]
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-6
    assert tokenize("Pay $1,250.00 now") == ["pay", "1,250.00", "now"]


def test_get_ocr_engine_falls_back(settings):
    assert isinstance(get_ocr_engine(settings), NoOCR)
    s = settings.model_copy(update={"ocr_engine": "tesseract"})
    assert get_ocr_engine(s).name in {"tesseract", "none"}


def test_pipeline_review_queue_approve_and_reject(settings, corpus_dir, tmp_path):
    scan = corpus_dir / "LF-1003" / "LF-1003_appraisal_addendum_scan.pdf"
    native = corpus_dir / "LF-1003" / "LF-1003_title_commitment.pdf"
    pipe = IngestionPipeline(settings, ocr=FakeOCR(0.41))
    r = pipe.ingest_file(scan, "LF-1003")
    assert r.status == "needs_review" and r.chunks == 0
    assert any("OCR_MIN_PAGE_CONF" in x for x in r.reasons)
    queue = pipe.store.list_review_queue()
    assert len(queue) == 1 and queue[0]["filename"] == scan.name
    assert pipe.store.iter_chunks() == []  # not searchable
    approved = pipe.approve_review(queue[0]["id"], "qa")
    assert approved.status == "indexed" and approved.chunks > 0
    metas = [m for _, _, m in pipe.store.iter_chunks()]
    assert all(m.source_type is SourceType.OCR and m.ocr_confidence == 0.41 for m in metas)

    good = IngestionPipeline(settings, store=pipe.store, vectors=pipe.vectors, ocr=FakeOCR(0.97))
    other = tmp_path / "scan2.pdf"
    doc = pymupdf.open(str(scan))
    doc.set_metadata({"title": "copy"})
    doc.save(str(other))
    doc.close()
    assert good.ingest_file(other, "LF-1003").status == "indexed"

    r2 = pipe.ingest_file(native, "LF-1003")
    assert r2.status == "indexed" and r2.chunks > 0
    assert pipe.ingest_file(native, "LF-1003").skipped
    assert pipe.ingest_file(native, "LF-1003", force=True).status == "indexed"
    assert ("Rowan Okonkwo", "name") in pipe.store.get_pii_terms() or pipe.store.get_pii_terms()

    flagged = pipe.ingest_file(scan, "LF-1003", force=True)
    rid = pipe.store.list_review_queue()[0]["id"]
    pipe.reject_review(rid, "qa")
    assert pipe.store.get_document(flagged.document_id).status == "rejected"


def test_pipeline_corrupt_pdf(settings, tmp_path):
    bad = tmp_path / "LF-9" / "broken.pdf"
    bad.parent.mkdir()
    bad.write_bytes(b"%PDF-1.4 not really")
    r = IngestionPipeline(settings).ingest_path(bad.parent)[0]
    assert r.status == "failed" and "parse" in r.reasons[0]


def test_vector_repo_filters(indexed_dir):
    from mortgage_rag.store import Store
    from mortgage_rag.vectorstore.base import SearchFilter, get_vector_repository

    repo = get_vector_repository(indexed_dir)
    store = Store(indexed_dir.db_path)
    q = HashEmbeddings().embed_query("appraised value of subject property")
    hits = repo.query(q, 5, SearchFilter(loan_file_ids=("LF-1004",), document_types=("appraisal",)))
    metas = store.get_chunks([h.chunk_id for h in hits])
    assert hits and all(
        m.loan_file_id == "LF-1004" and m.document_type.value == "appraisal" for _, m in metas.values()
    )
    assert repo.count() == store.chunk_count()
    assert Path(indexed_dir.chroma_path).exists()
