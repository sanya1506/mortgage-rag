"""Tiny flowing-layout PDF writer on top of PyMuPDF (used for the synthetic corpus and summary sheets)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf as fitz

PAGE_W, PAGE_H = 612, 792
MARGIN = 54
BODY_FONT, BOLD_FONT = "helv", "hebo"


@dataclass
class FlowPDF:
    body_size: float = 10.0
    line_h: float = 13.5
    doc: fitz.Document = field(default_factory=fitz.open)
    page: fitz.Page | None = None
    y: float = 0.0
    footer: str | None = None

    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = MARGIN
        if self.footer:
            n = len(self.doc)
            self.page.insert_text(
                (MARGIN, PAGE_H - 30), f"{self.footer}    Page {n}", fontname=BODY_FONT, fontsize=8
            )

    def _ensure(self, height: float) -> fitz.Page:
        if self.page is None or self.y + height > PAGE_H - MARGIN:
            self._new_page()
        assert self.page is not None
        return self.page

    def _wrap(self, text: str, font: str, size: float, width: float) -> list[str]:
        lines: list[str] = []
        for para in text.split("\n"):
            words, cur = para.split(), ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if fitz.get_text_length(cand, fontname=font, fontsize=size) <= width:
                    cur = cand
                else:
                    lines.append(cur)
                    cur = w
            lines.append(cur)
        return lines

    def title(self, text: str) -> None:
        page = self._ensure(40)
        page.insert_text((MARGIN, self.y + 16), text, fontname=BOLD_FONT, fontsize=15)
        self.y += 32

    def heading(self, text: str) -> None:
        page = self._ensure(self.line_h * 4)  # keep heading with following text
        self.y += 6
        page.insert_text((MARGIN, self.y + 11), text, fontname=BOLD_FONT, fontsize=11.5)
        self.y += self.line_h + 4

    def para(self, text: str, size: float | None = None) -> None:
        size = size or self.body_size
        for line in self._wrap(text, BODY_FONT, size, PAGE_W - 2 * MARGIN):
            page = self._ensure(self.line_h)
            page.insert_text((MARGIN, self.y + size), line, fontname=BODY_FONT, fontsize=size)
            self.y += self.line_h
        self.y += 5

    def table(self, rows: list[list[str]], col_widths: list[float] | None = None) -> None:
        ncol = len(rows[0])
        total = PAGE_W - 2 * MARGIN
        widths = col_widths or [total / ncol] * ncol
        row_h = 18.0
        self._ensure(row_h * min(len(rows), 4))
        for r_i, row in enumerate(rows):
            page = self._ensure(row_h)
            x = MARGIN
            for c_i, cell in enumerate(row):
                rect = fitz.Rect(x, self.y, x + widths[c_i], self.y + row_h)
                page.draw_rect(rect, color=(0, 0, 0), width=0.6)
                page.insert_text(
                    (x + 3, self.y + 12.5), cell, fontname=BOLD_FONT if r_i == 0 else BODY_FONT, fontsize=8.5
                )
                x += widths[c_i]
            self.y += row_h
        self.y += 8

    def page_break(self) -> None:
        self._new_page()

    def save(self, path: Path) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.doc)
        self.doc.save(str(path), garbage=3, deflate=True)
        self.doc.close()
        return n
