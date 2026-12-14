"""Rule-based document type detection (filename first, then first-page content)."""

from __future__ import annotations

import re

from mortgage_rag.schemas.metadata import DocumentType

_RULES: list[tuple[DocumentType, re.Pattern[str]]] = [
    (
        DocumentType.RESPA,
        re.compile(
            r"respa|servicing disclosure|escrow account disclosure|loan estimate|closing disclosure", re.I
        ),
    ),
    (DocumentType.APPRAISAL, re.compile(r"apprais", re.I)),
    (
        DocumentType.TITLE_INSURANCE,
        re.compile(r"title (insurance|commitment|policy)|commitment for title|_title_", re.I),
    ),
    (
        DocumentType.LOAN_AGREEMENT,
        re.compile(r"loan agreement|promissory note|mortgage note|loan_agreement|\bnote\b", re.I),
    ),
]


def detect_document_type(filename: str, first_page_text: str = "") -> DocumentType:
    for text in (filename.replace("-", "_"), first_page_text[:1500]):
        for dtype, pat in _RULES:
            if pat.search(text):
                return dtype
    return DocumentType.OTHER
