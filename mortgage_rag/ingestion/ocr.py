"""OCR engines (fallback for pages without a text layer) returning text + confidence in [0, 1]."""

from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from mortgage_rag.config import Settings


@dataclass
class OCRResult:
    text: str
    confidence: float  # mean word/line confidence in [0, 1]
    engine: str
    note: str | None = None


class OCREngine(Protocol):
    name: str

    def ocr_png(self, png: bytes) -> OCRResult: ...


class NoOCR:
    """Used when no OCR engine is available: image-only pages get confidence 0 and go to review."""

    name = "none"

    def ocr_png(self, png: bytes) -> OCRResult:
        return OCRResult("", 0.0, self.name, "no OCR engine configured/available")


class TesseractOCR:
    name = "tesseract"

    def __init__(self) -> None:
        import pytesseract  # optional dependency

        self._t = pytesseract
        self._t.get_tesseract_version()  # raises if the binary is missing

    def ocr_png(self, png: bytes) -> OCRResult:
        from PIL import Image

        img = Image.open(io.BytesIO(png))
        data = self._t.image_to_data(img, output_type=self._t.Output.DICT)
        words, confs = [], []
        for word, conf in zip(data["text"], data["conf"], strict=False):
            c = float(conf)
            if word.strip() and c >= 0:
                words.append(word)
                confs.append(c / 100.0)
        text = self._t.image_to_string(img)
        return OCRResult(text, sum(confs) / len(confs) if confs else 0.0, self.name)


class TextractOCR:
    name = "textract"

    def __init__(self, region: str | None = None) -> None:
        import boto3  # optional dependency

        self._client = boto3.client("textract", region_name=region)

    def ocr_png(self, png: bytes) -> OCRResult:
        resp = self._client.detect_document_text(Document={"Bytes": png})
        lines = [b for b in resp.get("Blocks", []) if b.get("BlockType") == "LINE"]
        text = "\n".join(b.get("Text", "") for b in lines)
        conf = sum(b.get("Confidence", 0.0) for b in lines) / len(lines) / 100.0 if lines else 0.0
        return OCRResult(text, conf, self.name)


class RapidOCREngine:
    """Local ONNX OCR (pip package, no system binary or cloud account): the bundled default.

    The bundled recognizer reads a whole text line through a 48x320 window, which on long English lines
    drops spaces ("ThisNoteismade...") and characters. So lines found by the detector are cut into words
    at the blank columns between them and each word is recognized on its own; words are re-joined with
    spaces. Digit look-alikes inside numbers ("2o", "5.ooo%") are then corrected."""

    name = "rapidocr"
    min_word_score = 0.3

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # dependency of the base install

        self._engine = RapidOCR()

    def ocr_png(self, png: bytes) -> OCRResult:
        import numpy as np
        from PIL import Image

        img = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
        boxes, _ = self._engine.text_detector(img)
        if boxes is None or len(boxes) == 0:
            return OCRResult("", 0.0, self.name, "no text detected on page image")
        boxes = self._engine.sorted_boxes(boxes)
        lines = self._engine.get_crop_img_list(img, boxes)
        spans = [(li, sp) for li, crop in enumerate(lines) for sp in split_words(crop)]
        crops = [_pad_narrow(lines[li][:, x0:x1]) for li, (x0, x1) in spans]
        rec = [
            (unicodedata.normalize("NFKC", t), float(sc)) for t, sc in self._engine.text_recognizer(crops)[0]
        ]
        # A narrow, doubtful piece ("1," read as a CJK glyph) is re-read together with the next word.
        retry = [
            i
            for i, ((li, (x0, x1)), (t, sc)) in enumerate(zip(spans, rec, strict=True))
            if (sc < 0.5 or not t.isascii()) and i + 1 < len(spans) and spans[i + 1][0] == li
        ]
        if retry:
            merged = [lines[spans[i][0]][:, spans[i][1][0] : spans[i + 1][1][1]] for i in retry]
            for i, (t, sc) in zip(retry, self._engine.text_recognizer(merged)[0], strict=True):
                t = unicodedata.normalize("NFKC", t)
                if t.isascii() and float(sc) >= 0.5:
                    rec[i], rec[i + 1] = (t, float(sc)), ("", 1.0)
        words: dict[int, list[str]] = {}
        weighted = chars = 0.0
        for (li, _), (text, score) in zip(spans, rec, strict=True):
            text = "".join(c for c in text if c.isascii()).strip()
            if text and score >= self.min_word_score:
                words.setdefault(li, []).append(text)
                weighted += score * len(text)  # long words dominate, as in a page read
                chars += len(text)
        # merge detector boxes that sit on the same visual row, then order each row left to right
        items = sorted(
            (float(box[:, 1].mean()), float(box[:, 0].min()), float(np.ptp(box[:, 1])), words[li])
            for li, box in enumerate(boxes)
            if li in words
        )
        rows: list[list[tuple[float, list[str]]]] = []
        row_y = row_h = 0.0
        for yc, x0, hgt, ws in items:
            if rows and abs(yc - row_y) < 0.5 * max(row_h, hgt):
                rows[-1].append((x0, ws))
            else:
                rows.append([(x0, ws)])
                row_y, row_h = yc, hgt
        joined = [" ".join(w for _, ws in sorted(row) for w in ws) for row in rows]
        text = "\n".join(fix_digits(line) for line in joined)
        conf = weighted / chars if chars else 0.0
        # A page with plenty of ink of which almost nothing was read is unreadable, however sure the
        # recognizer is about the few words it did read.
        ink = int((img.mean(axis=2) < 140).sum())
        read = sum(not c.isspace() for c in text)
        if ink > 50_000 and read < ink / 1000:
            return OCRResult(
                text, min(conf, 0.3), self.name, "page has content but little text could be read"
            )
        return OCRResult(text, conf, self.name)


def split_words(crop, min_gap_ratio: float = 0.3) -> list[tuple[int, int]]:
    """Column spans of the words in a text-line image (cut at blank runs >= min_gap_ratio * height)."""

    gray = crop.mean(axis=2) if crop.ndim == 3 else crop
    h, w = gray.shape
    if h < 8 or w < 2 * h:
        return [(0, w)]
    ink = gray < min(gray.mean() - 0.5 * gray.std(), 160)
    cols = ink.sum(axis=0) > max(1, int(0.04 * h))
    gap = max(3, int(min_gap_ratio * h))
    segments, start, blank = [], None, 0
    for x, has_ink in enumerate(cols):
        if has_ink:
            if start is None:
                start = x
            blank = 0
        elif start is not None:
            blank += 1
            if blank >= gap:
                segments.append((start, x - blank + 1))
                start, blank = None, 0
    if start is not None:
        segments.append((start, w - blank))
    if len(segments) <= 1:
        return [(0, w)]
    pad = max(2, h // 8)
    return [(max(0, a - pad), min(w, b + pad)) for a, b in segments if b - a >= 2]


def _pad_narrow(word):
    """Single characters are too narrow for the recognizer's window: add white margins."""
    import numpy as np

    h, w = word.shape[:2]
    if w >= 1.5 * h:
        return word
    side = int((1.5 * h - w) / 2) + 1
    pad = np.full((h, side, *word.shape[2:]), 255, dtype=word.dtype)
    return np.concatenate([pad, word, pad], axis=1)


_MONTH_DOT = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2})[.;]\s*(\d{4})\b"
)
_MONTH_NAMES = "January|February|March|April|May|June|July|August|September|October|November|December"
_GLUED_MONTH = re.compile(rf"\b(\d{{1,2}})({_MONTH_NAMES})\b")
_GLUED_YEAR = re.compile(rf"\b((?:{_MONTH_NAMES})\s+\d{{1,2}}),(\d{{4}})\b")
_DOTTED_THOUSANDS = re.compile(r"\b(\d{1,3})((?:\.\d{3})+)\.(\d{2})\b")
_DIGIT_TOKEN = re.compile(r"[$(]?[\dOoIl][\dOoIl.,]*[%)]?")
_DIGIT_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1"})


def fix_digits(line: str) -> str:
    """'2o years' -> '20 years', '5.ooo%' -> '5.000%'; only in tokens that already contain a digit."""

    def fix(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok.translate(_DIGIT_MAP) if any(c.isdigit() for c in tok) else tok

    line = _DIGIT_TOKEN.sub(fix, line)
    # "450.000.00" -> "450,000.00": a comma read as a period inside an amount with cents
    line = _MONTH_DOT.sub(r"\1 \2, \3", line)  # "August 6. 2026" -> "August 6, 2026"
    line = _GLUED_MONTH.sub(r"\1 \2", line)  # "1December 2026" -> "1 December 2026"
    line = _GLUED_YEAR.sub(r"\1, \2", line)  # "October 1,2026" -> "October 1, 2026"
    return _DOTTED_THOUSANDS.sub(lambda m: m[1] + m[2].replace(".", ",") + "." + m[3], line)


_ENGINES = {"tesseract": TesseractOCR, "rapidocr": RapidOCREngine}


@lru_cache(maxsize=4)
def _build(name: str) -> OCREngine:
    if name == "textract":
        import os

        return TextractOCR(os.environ.get("AWS_REGION"))
    return _ENGINES[name]()


def get_ocr_engine(settings: Settings) -> OCREngine:
    """Configured engine; "auto" tries Tesseract, then the bundled RapidOCR. Missing ones fall back to
    NoOCR, so image-only pages get confidence 0 and go to the review queue instead of being indexed blind."""
    order = ["tesseract", "rapidocr"] if settings.ocr_engine == "auto" else [settings.ocr_engine]
    for name in order:
        if name == "none":
            break
        try:
            return _build(name)
        except Exception:  # missing binary / package / credentials
            continue
    return NoOCR()
