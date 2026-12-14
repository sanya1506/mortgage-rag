"""OCR quality gate: documents whose OCR confidence is below threshold are not auto-indexed."""

from __future__ import annotations

from dataclasses import dataclass, field

from mortgage_rag.ingestion.loader import PageText
from mortgage_rag.schemas.metadata import SourceType


@dataclass
class GateResult:
    passed: bool
    doc_confidence: float | None
    reasons: list[str] = field(default_factory=list)
    ocr_pages: int = 0


def evaluate_quality(pages: list[PageText], min_page_conf: float, min_doc_conf: float) -> GateResult:
    """Per-page and per-document OCR confidence check.

    Document confidence is the mean confidence over OCR pages (native-text pages are not OCR'd and
    don't dilute the score). Documents with no OCR pages pass with ``doc_confidence=None``.
    """
    reasons: list[str] = []
    if not pages:
        return GateResult(False, None, ["document has no pages"])
    ocr_pages = [p for p in pages if p.source_type is SourceType.OCR]
    if not ocr_pages:
        if not any(p.text.strip() for p in pages):
            return GateResult(False, None, ["no extractable text"])
        return GateResult(True, None, [], 0)
    for p in ocr_pages:
        conf = p.ocr_confidence or 0.0
        if conf < min_page_conf:
            note = f" ({p.ocr_note})" if p.ocr_note else ""
            reasons.append(
                f"page {p.page_number}: OCR confidence {conf:.2f} < OCR_MIN_PAGE_CONF {min_page_conf:.2f}{note}"
            )
        if not p.text.strip():
            reasons.append(f"page {p.page_number}: OCR produced no text")
    doc_conf = round(sum(p.ocr_confidence or 0.0 for p in ocr_pages) / len(ocr_pages), 4)
    if doc_conf < min_doc_conf:
        reasons.append(f"document OCR confidence {doc_conf:.2f} < OCR_MIN_DOC_CONF {min_doc_conf:.2f}")
    return GateResult(not reasons, doc_conf, reasons, len(ocr_pages))
