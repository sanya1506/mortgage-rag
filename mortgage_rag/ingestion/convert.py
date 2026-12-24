"""Normalize uploads to PDF so every format gets the same pipeline: page numbers, citations, previews, OCR.

- PDF: used as is.
- Images (PNG/JPG/TIFF/BMP, multi-page TIFF included): wrapped into an image-only PDF -> OCR path.
- Word (.docx): headings, paragraphs and tables rendered to a paginated PDF (headings stay headings,
  so section-aware chunking still works).
- Text (.txt/.md): rendered to a paginated PDF; ALL-CAPS / numbered heading lines are kept as lines.

The original upload is kept next to the generated PDF; citations name the original file.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pymupdf

PDF_EXT = {".pdf"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
WORD_EXT = {".docx"}
TEXT_EXT = {".txt", ".md"}
SUPPORTED_EXT = PDF_EXT | IMAGE_EXT | WORD_EXT | TEXT_EXT
UPLOAD_TYPES = sorted(e.lstrip(".") for e in SUPPORTED_EXT)

_CSS = """
body { font-family: sans-serif; font-size: 10pt; line-height: 1.35; }
h1 { font-size: 15pt; font-weight: bold; margin: 8pt 0 6pt 0; }
h2 { font-size: 12pt; font-weight: bold; margin: 10pt 0 4pt 0; }
h3 { font-size: 11pt; font-weight: bold; margin: 8pt 0 3pt 0; }
p { margin: 0 0 5pt 0; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; }
td { border: 0.5pt solid #888; padding: 2pt 4pt; font-size: 9pt; }
"""


# A line that is a list item or a "Label: value" row, never to be merged with its neighbours.
LIST_LINE = re.compile(r"^(?:[-*\u2022]\s+|[-*\u2022](?=[A-Z])|\d{1,2}[.)]\s+|[A-Z][\w ()&/'-]{1,40}:\s+\S)")


class UnsupportedFileError(ValueError):
    pass


def converted_pdf_path(src: Path) -> Path:
    return src if src.suffix.lower() in PDF_EXT else src.with_name(src.name + ".pdf")


def to_pdf(src: Path) -> Path:
    """Return a PDF for ``src`` (the file itself, or a generated sibling ``<name>.<ext>.pdf``)."""
    src = Path(src)
    ext = src.suffix.lower()
    if ext in PDF_EXT:
        return src
    if ext not in SUPPORTED_EXT:
        raise UnsupportedFileError(
            f"unsupported file type '{ext or src.name}'; supported: {', '.join(UPLOAD_TYPES)}"
        )
    out = converted_pdf_path(src)
    if ext in IMAGE_EXT:
        _image_to_pdf(src, out)
    elif ext in WORD_EXT:
        _html_to_pdf(_docx_to_html(src), out)
    else:
        _html_to_pdf(_text_to_html(src.read_text(encoding="utf-8", errors="replace")), out)
    return out


def _image_to_pdf(src: Path, out: Path) -> None:
    img = pymupdf.open(str(src))  # multi-page TIFFs open as several pages
    pdf = pymupdf.open()
    for page in img:
        pix = page.get_pixmap()
        w, h = pix.width, pix.height
        scale = 612 / w if w else 1.0  # US-letter width; keeps aspect ratio
        p = pdf.new_page(width=612, height=max(h * scale, 72))
        p.insert_image(p.rect, pixmap=pix)
    if pdf.page_count == 0:
        raise UnsupportedFileError(f"could not read any image from {src.name}")
    pdf.save(str(out))


def _text_to_html(text: str) -> str:
    from mortgage_rag.ingestion.loader import looks_like_heading

    parts: list[str] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            parts.append(f"<p>{html.escape(' '.join(para))}</p>")
            para.clear()

    for raw in text.splitlines():
        line = raw.strip().lstrip("#").strip() if raw.lstrip().startswith("#") else raw.strip()
        if not line:
            flush()
        elif raw.lstrip().startswith("#") or looks_like_heading(line):
            flush()
            parts.append(f"<h2>{html.escape(line)}</h2>")
        elif LIST_LINE.match(line):  # bullets and "Label: value" rows keep their own line
            flush()
            parts.append(f"<p>{html.escape(line)}</p>")
        else:
            para.append(line)
    flush()
    return "".join(parts) or "<p></p>"


def _docx_to_html(src: Path) -> str:
    import docx  # python-docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(src))
    parts: list[str] = []
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, d)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            if style == "title":
                parts.append(f"<h1>{html.escape(text)}</h1>")
            elif style.startswith("heading"):
                level = 2 if style in ("heading", "heading 1") else 3
                parts.append(f"<h{level}>{html.escape(text.upper())}</h{level}>")
            else:
                parts.append(f"<p>{html.escape(text)}</p>")
        elif tag == "tbl":
            rows = []
            for row in Table(child, d).rows:
                cells = "".join(f"<td>{html.escape(c.text.strip())}</td>" for c in row.cells)
                rows.append(f"<tr>{cells}</tr>")
            parts.append(f"<table>{''.join(rows)}</table>")
    return "".join(parts) or "<p></p>"


def _html_to_pdf(body: str, out: Path) -> None:
    story = pymupdf.Story(html=f"<body>{body}</body>", user_css=_CSS)
    writer = pymupdf.DocumentWriter(str(out))
    mediabox = pymupdf.paper_rect("letter")
    where = pymupdf.Rect(mediabox.x0 + 54, mediabox.y0 + 54, mediabox.x1 - 54, mediabox.y1 - 54)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
