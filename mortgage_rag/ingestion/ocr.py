"""OCR engines (fallback for pages without a text layer) returning text + confidence in [0, 1]."""

from __future__ import annotations

import io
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
    """Local ONNX OCR (pip package, no system binary or cloud account): the bundled default."""

    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # optional dependency (extra "ocr")

        self._engine = RapidOCR()

    def ocr_png(self, png: bytes) -> OCRResult:
        result, _ = self._engine(png)
        if not result:
            return OCRResult("", 0.0, self.name, "no text detected on page image")
        # result rows: [box(4 points), text, confidence]; order top-to-bottom, then left-to-right
        rows = sorted(result, key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))
        text = "\n".join(str(r[1]) for r in rows)
        conf = sum(float(r[2]) for r in rows) / len(rows)
        return OCRResult(text, conf, self.name)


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
