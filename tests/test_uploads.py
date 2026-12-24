"""Adding your own documents: every supported format becomes searchable, and refusals explain the scope."""

from __future__ import annotations

import shutil
from pathlib import Path

import pymupdf
import pytest

from mortgage_rag.ingestion.convert import UnsupportedFileError, converted_pdf_path, to_pdf
from mortgage_rag.ingestion.ocr import NoOCR, OCRResult
from mortgage_rag.ingestion.pipeline import IngestionPipeline
from mortgage_rag.schemas.answers import NO_ANSWER_TEXT
from mortgage_rag.service import RAGService

LATE = (
    "If Lender has not received the full amount of any monthly payment by the end of fifteen (15) "
    "calendar days after the date it is due, Borrower will pay a late charge of 5.000% of the overdue payment."
)


class FakeOCR:
    """Deterministic OCR double (the real RapidOCR engine is exercised in test_rapidocr_reads_rendered_page)."""

    name = "fake"

    def ocr_png(self, png: bytes) -> OCRResult:
        return OCRResult(f"6. LATE CHARGES\n{LATE}", 0.93, self.name)


def _docx(path: Path) -> Path:
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_heading("Escrow Waiver Agreement", 0)
    d.add_heading("1. Escrow Waiver", 1)
    d.add_paragraph("The escrow waiver fee is $1,250.00, payable at closing.")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Waiver fee", "$1,250.00"
    d.save(path)
    return path


def _image(path: Path) -> Path:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 300), False)
    pix.clear_with(255)
    pix.save(str(path))
    return path


@pytest.fixture()
def workspace(indexed_dir, tmp_path):
    """A private copy of the shared test index, so uploads don't leak into other tests."""
    s = indexed_dir.model_copy(update={"data_dir": tmp_path / "index"})
    shutil.copytree(indexed_dir.data_dir, s.data_dir)
    svc = RAGService(s)
    pipe = IngestionPipeline(
        s, store=svc.store, vectors=svc.vectors, embeddings=svc.embeddings, ocr=FakeOCR()
    )
    return svc, pipe, tmp_path


def test_convert_formats(tmp_path):
    txt = tmp_path / "letter.txt"
    txt.write_text("HOA DUES LETTER\n\nThe monthly HOA dues are $185.00.\n", encoding="utf-8")
    md = tmp_path / "notes.md"
    md.write_text("# Notes\nBorrower asked about escrow.\n", encoding="utf-8")
    for src in (txt, md, _docx(tmp_path / "w.docx"), _image(tmp_path / "photo.png")):
        out = to_pdf(src)
        assert out == converted_pdf_path(src) and out.exists()
        with pymupdf.open(out) as doc:
            assert doc.page_count >= 1
    assert "HOA dues" in pymupdf.open(to_pdf(txt))[0].get_text()
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF")
    assert to_pdf(pdf) == pdf
    with pytest.raises(UnsupportedFileError, match="supported"):
        to_pdf(tmp_path / "sheet.xlsx")


def test_upload_each_format_and_ask(workspace):
    svc, pipe, tmp = workspace
    d = tmp / "up"
    d.mkdir()
    (d / "hoa.txt").write_text(
        "HOA DUES LETTER\n\nThe monthly HOA dues for 14 Birch Lane are $185.00.\n", "utf-8"
    )
    _docx(d / "escrow.docx")
    _image(d / "scan.png")  # blank image: only the (fake) OCR text makes it searchable
    (d / "bad.xlsx").write_bytes(b"PK junk")
    reports = {r.filename: r for r in pipe.ingest_path(d, "MY-DOCS")}
    # folder scan: supported files only, and never our own converted copies (*.docx.pdf etc.)
    assert set(reports) == {"hoa.txt", "escrow.docx", "scan.png"}
    assert all(r.status == "indexed" for r in reports.values())
    bad = pipe.ingest_file(d / "bad.xlsx", "MY-DOCS")  # a direct upload is rejected with a reason
    assert bad.status == "failed" and "unsupported" in bad.reasons[0]
    assert {r.filename for r in pipe.ingest_path(d, "MY-DOCS")} == set(reports)  # re-scan: still no copies
    assert "MY-DOCS" in svc.store.list_loan_files()

    a = svc.ask("What are the monthly HOA dues for 14 Birch Lane?", log=False)
    assert not a.no_answer and "$185.00" in a.answer and a.citations[0].filename == "hoa.txt"
    a = svc.ask("what is the escrow waiver fee for my-docs?", log=False)
    assert not a.no_answer and "$1,250.00" in a.answer and a.citations[0].filename == "escrow.docx"
    a = svc.ask("What is the late charge for MY-DOCS?", log=False)
    assert not a.no_answer and "5.000%" in a.answer and a.citations[0].filename == "scan.png"
    assert svc.detect_scope("late charge for my-docs")[0].loan_file_ids == ("MY-DOCS",)


def test_scan_without_ocr_goes_to_review_with_reason(workspace):
    svc, pipe, tmp = workspace
    pipe.ocr = NoOCR()
    rep = pipe.ingest_file(_image(tmp / "photo.png"), "MY-DOCS")
    assert rep.status == "needs_review"
    assert "no OCR engine" in rep.reasons[0]
    a = svc.ask("What is the late charge for MY-DOCS?", log=False)
    assert a.answer == NO_ANSWER_TEXT
    assert "not searchable yet" in a.scope_note and "photo.png (needs_review)" in a.scope_note


def test_refusal_explains_fixed_document_set(workspace):
    svc, _, _ = workspace
    a = svc.ask("What is the flood zone for LF-2999?", log=False)
    assert a.no_answer and a.answer == NO_ANSWER_TEXT
    assert "LF-2999 is not among the indexed loan files" in a.scope_note
    assert "only search the documents that have been added" in a.scope_note
    a = svc.ask("Who is the listing real estate agent?", log=False)
    assert a.no_answer and "indexed document(s)" in a.scope_note


def test_rapidocr_reads_rendered_page(tmp_path):
    pytest.importorskip("rapidocr_onnxruntime")
    from mortgage_rag.ingestion.ocr import RapidOCREngine

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=200)
    page.insert_text((40, 80), "LATE CHARGE OF 5 PERCENT", fontsize=22)
    res = RapidOCREngine().ocr_png(page.get_pixmap(dpi=150).tobytes("png"))
    assert "LATE" in res.text.upper() and res.confidence > 0.7


def test_offline_matcher_synonyms_values_and_fragments():
    from mortgage_rag.llm.extractive import _is_fragment
    from mortgage_rag.retrieval.rerank import LexicalReranker
    from mortgage_rag.retrieval.text import expand, split_sentences, stem

    assert stem("premium") in expand(stem("penalty"))
    r = LexicalReranker()
    assert r.score("prepayment penalty", "repay early without a prepayment premium") > 0.6
    assert (
        split_sentences("The charge is not compounded. 2.7 Prepayment. You may prepay.")[1]
        == "2.7 Prepayment."
    )
    assert _is_fragment("component is estimated at", 3, 4) and _is_fragment("and the rest.", 0, 2)
    assert not _is_fragment("The rate is 6.25%.", 3, 4)


def test_several_questions_about_one_uploaded_document(workspace):
    svc, pipe, tmp = workspace
    doc = tmp / "agreement.txt"
    doc.write_text(
        "CREDIT FACILITY AGREEMENT\n\n"
        "2.1 Interest basis. The security interest is perfected by the mortgage. Interest accrues on the "
        "outstanding principal at a fixed nominal annual rate of 6.25%.\n\n"
        "2.7 Prepayment. The Borrower may prepay in full without a prepayment premium.\n\n"
        "3.1 Escrow. The initial monthly escrow component is estimated at USD 450.00.\n",
        encoding="utf-8",
    )
    assert pipe.ingest_file(doc, "MY-DOCS").status == "indexed"
    from mortgage_rag.vectorstore.base import SearchFilter

    flt = SearchFilter(loan_file_ids=("MY-DOCS",))
    expect = {
        "What is the interest rate?": "6.25%",
        "Is there a prepayment penalty?": "without a prepayment premium",
        "What is the initial monthly escrow amount?": "USD 450.00",
    }
    for q, needle in expect.items():
        a = svc.ask(q, flt=flt, log=False)
        assert not a.no_answer and needle in a.answer, (q, a.answer)
        assert a.citations[0].filename == "agreement.txt"
