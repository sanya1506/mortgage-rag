"""OCR engines (fallback for pages without a text layer) returning text + confidence in [0, 1]."""

from __future__ import annotations

import io
from dataclasses import dataclass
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


def get_ocr_engine(settings: Settings) -> OCREngine:
    try:
        if settings.ocr_engine == "tesseract":
            return TesseractOCR()
        if settings.ocr_engine == "textract":
            import os

            return TextractOCR(os.environ.get("AWS_REGION"))
    except Exception:  # missing binary / package / credentials -> safe fallback (pages go to review)
        return NoOCR()
    return NoOCR()
