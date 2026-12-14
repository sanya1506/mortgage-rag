"""PDF loading: PyMuPDF text (+ font info for headings), pdfplumber tables, OCR fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from mortgage_rag.ingestion.cleaning import (
    dehyphenate,
    find_repeating_lines,
    is_boilerplate,
    normalize_line,
)
from mortgage_rag.ingestion.ocr import NoOCR, OCREngine
from mortgage_rag.schemas.metadata import SourceType

HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*\.?)|(?:SECTION|ARTICLE)\s+[\dIVXLC]+\.?|SCHEDULE\s+[A-Z](?:,\s*PART\s+[IVX]+)?|EXHIBIT\s+[A-Z])"
    r"\s*[-:.]?\s*[A-Z][A-Za-z0-9 ,;:'()&/\-]{2,}$"
)
PAGE_FOOTER_RE = re.compile(r"\bpage\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE)
BOLD_FLAG = 1 << 4


@dataclass
class Line:
    text: str
    is_heading: bool = False
    y0: float = 0.0
    x0: float = 0.0
    block_break: bool = False  # a paragraph break precedes this line


@dataclass
class PageText:
    page_number: int
    text: str
    source_type: SourceType
    ocr_confidence: float | None
    headings: list[tuple[int, str]] = field(default_factory=list)  # (char offset, title)
    n_tables: int = 0
    ocr_note: str | None = None


def looks_like_heading(text: str) -> bool:
    t = text.strip()
    if not (3 <= len(t) <= 110) or t.endswith((",", ";")):
        return False
    if HEADING_RE.match(t):
        letters = [c for c in t if c.isalpha()]
        return bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.6
    letters = [c for c in t if c.isalpha()]
    return len(letters) >= 6 and all(c.isupper() for c in letters) and len(t.split()) <= 12


def _native_lines(page: pymupdf.Page) -> list[Line]:
    d = page.get_text("dict", sort=True)
    sizes: list[float] = []
    raw: list[tuple[str, float, bool, float, float, bool]] = []
    for block in d.get("blocks", []):
        if block.get("type") != 0:
            continue
        first = True
        for ln in block.get("lines", []):
            spans = [s for s in ln.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            text = "".join(s["text"] for s in ln["spans"])
            size = max(s["size"] for s in spans)
            bold = all(s["flags"] & BOLD_FLAG or "bold" in s.get("font", "").lower() for s in spans)
            sizes.extend(s["size"] for s in spans)
            raw.append((text, size, bold, ln["bbox"][1], ln["bbox"][0], first))
            first = False
    body = sorted(sizes)[len(sizes) // 2] if sizes else 10.0
    out = []
    for text, size, bold, y0, x0, first in raw:
        clean = normalize_line(text)
        if not clean:
            continue
        styled = bold or size >= body + 1.5
        heading = (styled and looks_like_heading(clean)) or (
            styled and len(clean) < 90 and HEADING_RE.match(clean) is not None
        )
        out.append(Line(clean, heading, y0, x0, first))
    return out


TableList = list[tuple[tuple[float, float, float, float], list[list[str]]]]


def _clean_rows(raw: list[list[str | None]]) -> list[list[str]]:
    rows = [[normalize_line(c or "") for c in row] for row in raw]
    return [r for r in rows if any(r)]


def _tables(pdf_path: Path, page_indices: list[int], extractor: str = "pdfplumber") -> dict[int, TableList]:
    """pdfplumber table extraction for the given 0-based pages (file opened once); extractor="none" skips."""
    if not page_indices or extractor == "none":
        return {}
    import pdfplumber

    out: dict[int, TableList] = {}
    with pdfplumber.open(str(pdf_path), pages=[i + 1 for i in page_indices]) as pdf:
        for idx, page in zip(page_indices, pdf.pages, strict=True):
            found = []
            for t in page.find_tables():
                rows = _clean_rows(t.extract())
                if rows:
                    found.append((t.bbox, rows))
            out[idx] = found
    return out


def _merge_tables(
    lines: list[Line], tables: list[tuple[tuple[float, float, float, float], list[list[str]]]]
) -> list[Line]:
    """Replace PyMuPDF lines inside table areas with pipe-delimited pdfplumber rows."""
    for bbox, rows in tables:
        x0, top, x1, bottom = bbox
        inside = [i for i, ln in enumerate(lines) if top - 2 <= ln.y0 <= bottom and x0 - 2 <= ln.x0 <= x1]
        insert_at = inside[0] if inside else len(lines)
        keep = [ln for i, ln in enumerate(lines) if i not in set(inside)]
        table_lines = [Line("| " + " | ".join(r) + " |", False, top, x0, j == 0) for j, r in enumerate(rows)]
        before = sum(1 for i in range(insert_at) if i not in set(inside))
        lines = keep[:before] + table_lines + keep[before:]
    return lines


def _ocr_lines(text: str) -> list[Line]:
    out, prev_blank = [], True
    for raw in text.splitlines():
        clean = normalize_line(raw)
        if not clean:
            prev_blank = True
            continue
        out.append(Line(clean, looks_like_heading(clean), 0, 0, prev_blank))
        prev_blank = False
    return out


def _assemble(lines: list[Line], page_number: int) -> tuple[str, list[tuple[int, str]]]:
    parts: list[str] = []
    headings: list[tuple[int, str]] = []
    pos = 0
    for i, ln in enumerate(lines):
        sep = "" if i == 0 else ("\n\n" if (ln.block_break or ln.is_heading) else "\n")
        pos += len(sep)
        if ln.is_heading:
            headings.append((pos, ln.text))
        parts.append(sep + ln.text)
        pos += len(ln.text)
    return "".join(parts), headings


def load_pdf(
    path: Path,
    ocr: OCREngine | None = None,
    native_text_min_chars: int = 40,
    extract_tables: bool = True,
    ocr_dpi: int = 300,
    table_extractor: str = "pdfplumber",
) -> list[PageText]:
    ocr = ocr or NoOCR()
    pages_lines: list[list[Line]] = []
    meta: list[tuple[SourceType, float | None, int, str | None]] = []
    table_pages: list[int] = []
    with pymupdf.open(str(path)) as doc:
        for idx, page in enumerate(doc):
            lines = _native_lines(page)
            n_chars = sum(len(ln.text) for ln in lines)
            if n_chars >= native_text_min_chars:
                if extract_tables and len(page.get_drawings()) >= 8:
                    table_pages.append(idx)
                pages_lines.append(lines)
                meta.append((SourceType.NATIVE_TEXT, None, 0, None))
            else:
                png = page.get_pixmap(dpi=ocr_dpi).tobytes("png")
                res = ocr.ocr_png(png)
                pages_lines.append(_ocr_lines(res.text))
                meta.append((SourceType.OCR, round(max(0.0, min(1.0, res.confidence)), 4), 0, res.note))
    for idx, tables in _tables(path, table_pages, table_extractor).items():
        pages_lines[idx] = _merge_tables(pages_lines[idx], tables)
        src, conf, _, note = meta[idx]
        meta[idx] = (src, conf, len(tables), note)
    repeating = find_repeating_lines([[ln.text for ln in pl] for pl in pages_lines])
    out: list[PageText] = []
    for i, (lines, (src, conf, n_tables, note)) in enumerate(zip(pages_lines, meta, strict=True)):
        kept = [
            ln
            for ln in lines
            if not is_boilerplate(ln.text, repeating)
            and not (PAGE_FOOTER_RE.search(ln.text) and len(ln.text) < 100)
        ]
        texts = dehyphenate([ln.text for ln in kept])
        if len(texts) != len(kept):  # dehyphenation merged lines; drop heading flags of merged ones
            kept = [Line(t) for t in texts]
        text, headings = _assemble(kept, i + 1)
        out.append(PageText(i + 1, text, src, conf, headings, n_tables, note))
    return out
