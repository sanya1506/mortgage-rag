"""Chunk metadata schema: the single contract shared by ingestion, retrieval, citations and logs.

Defined before any ingestion code. Every chunk is validated against this model on write; invalid
chunks are rejected (``MetadataValidationError``). See docs/metadata.md.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

SCHEMA_VERSION = "1.0"

_CHUNK_ID_RE = re.compile(
    r"^(?P<doc>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}):(?P<page>\d+):(?P<idx>\d+)$"
)


class DocumentType(StrEnum):
    LOAN_AGREEMENT = "loan_agreement"
    RESPA = "respa"
    APPRAISAL = "appraisal"
    TITLE_INSURANCE = "title_insurance"
    OTHER = "other"


class SourceType(StrEnum):
    NATIVE_TEXT = "native_text"
    OCR = "ocr"


class MetadataValidationError(ValueError):
    """Raised when a chunk's metadata fails validation and must not be written."""


def make_chunk_id(document_id: uuid.UUID | str, page_number: int, chunk_index: int) -> str:
    """Deterministic chunk id: ``{document_id}:{page}:{chunk_index}``."""
    return f"{uuid.UUID(str(document_id))}:{int(page_number)}:{int(chunk_index)}"


def parse_chunk_id(chunk_id: str) -> tuple[uuid.UUID, int, int]:
    m = _CHUNK_ID_RE.match(chunk_id)
    if not m:
        raise MetadataValidationError(f"malformed chunk_id: {chunk_id!r}")
    return uuid.UUID(m["doc"]), int(m["page"]), int(m["idx"])


class ChunkMetadata(BaseModel):
    """Metadata attached to every indexed chunk.

    ``page_number`` is 1-based. ``chunk_index`` is 0-based and unique within a (document, page).
    ``char_start``/``char_end`` are offsets into the cleaned page text.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, use_enum_values=False)

    document_id: uuid.UUID
    loan_file_id: str = Field(min_length=1, max_length=64)
    filename: str = Field(min_length=1, max_length=255)
    document_type: DocumentType
    upload_timestamp: datetime
    chunk_id: str
    chunk_index: int = Field(ge=0)
    page_number: int = Field(ge=1)
    section_title: str | None = Field(default=None, max_length=300)
    char_start: int = Field(ge=0)
    char_end: int = Field(gt=0)
    source_type: SourceType
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    embedding_model: str = Field(min_length=1)
    schema_version: str = SCHEMA_VERSION

    @field_validator("upload_timestamp")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("upload_timestamp must be timezone-aware")
        return v.astimezone(UTC)

    @field_validator("section_title")
    @classmethod
    def _clean_section(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = " ".join(v.split())
        return v or None

    @model_validator(mode="after")
    def _consistency(self) -> ChunkMetadata:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        expected = make_chunk_id(self.document_id, self.page_number, self.chunk_index)
        if self.chunk_id != expected:
            raise ValueError(f"chunk_id {self.chunk_id!r} != expected {expected!r}")
        if self.source_type is SourceType.OCR and self.ocr_confidence is None:
            raise ValueError("ocr_confidence is required when source_type == 'ocr'")
        if self.source_type is SourceType.NATIVE_TEXT and self.ocr_confidence is not None:
            raise ValueError("ocr_confidence must be null for native_text chunks")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version!r}")
        return self

    # ---- serialisation helpers for vector DBs (flat, primitive values only) ----
    def to_flat_dict(self) -> dict[str, str | int | float | bool]:
        """Flat primitive dict for vector stores (Chroma rejects None / nested values)."""
        out: dict[str, str | int | float | bool] = {}
        for key, value in self.model_dump(mode="json").items():
            if value is None:
                continue
            out[key] = value
        return out

    @classmethod
    def from_flat_dict(cls, data: dict[str, Any]) -> ChunkMetadata:
        return cls.validate_strict(data)

    @classmethod
    def validate_strict(cls, data: dict[str, Any]) -> ChunkMetadata:
        """Validate raw data, converting pydantic errors into ``MetadataValidationError``."""
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise MetadataValidationError(str(exc)) from exc


def citation_label(meta: ChunkMetadata) -> str:
    """Human-readable citation, e.g. ``loan_agreement.pdf, p. 3, §5 Prepayment``."""
    label = f"{meta.filename}, p. {meta.page_number}"
    if meta.section_title:
        label += f", § {meta.section_title}"
    return label
