import uuid
from datetime import UTC, datetime

import pytest

from mortgage_rag.schemas.metadata import (
    ChunkMetadata,
    DocumentType,
    MetadataValidationError,
    SourceType,
    citation_label,
    make_chunk_id,
    parse_chunk_id,
)

DOC = uuid.UUID("12345678-1234-5678-1234-567812345678")


def _valid(**over):
    base = dict(
        document_id=DOC,
        loan_file_id="LF-1001",
        filename="a.pdf",
        document_type="loan_agreement",
        upload_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        chunk_id=make_chunk_id(DOC, 3, 1),
        chunk_index=1,
        page_number=3,
        section_title="  11.  PREPAYMENT  ",
        char_start=0,
        char_end=10,
        source_type="native_text",
        ocr_confidence=None,
        embedding_model="hash-384-v1",
    )
    base.update(over)
    return base


def test_valid_roundtrip_flat():
    m = ChunkMetadata.validate_strict(_valid())
    assert m.section_title == "11. PREPAYMENT"
    assert m.document_type is DocumentType.LOAN_AGREEMENT
    flat = m.to_flat_dict()
    assert "ocr_confidence" not in flat and flat["document_id"] == str(DOC)
    assert ChunkMetadata.from_flat_dict(flat) == m
    assert citation_label(m) == "a.pdf, p. 3, § 11. PREPAYMENT"


def test_chunk_id_deterministic_and_parse():
    cid = make_chunk_id(str(DOC), 2, 0)
    assert cid == f"{DOC}:2:0"
    assert parse_chunk_id(cid) == (DOC, 2, 0)
    with pytest.raises(MetadataValidationError):
        parse_chunk_id("nope")


@pytest.mark.parametrize(
    "override",
    [
        {"chunk_id": "wrong"},
        {"page_number": 0, "chunk_id": make_chunk_id(DOC, 0, 1)},
        {"char_end": 0},
        {"char_start": 10, "char_end": 10},
        {"document_type": "invoice"},
        {"source_type": "ocr"},  # missing confidence
        {"ocr_confidence": 0.9},  # native text with confidence
        {"ocr_confidence": 1.5, "source_type": "ocr"},
        {"upload_timestamp": datetime(2026, 1, 1)},  # naive
        {"schema_version": "0.9"},
        {"unexpected": 1},
        {"loan_file_id": ""},
    ],
)
def test_invalid_rejected(override):
    with pytest.raises(MetadataValidationError):
        ChunkMetadata.validate_strict(_valid(**override))


def test_ocr_chunk_valid():
    m = ChunkMetadata.validate_strict(_valid(source_type="ocr", ocr_confidence=0.81, section_title=None))
    assert m.source_type is SourceType.OCR and m.section_title is None
    assert citation_label(m) == "a.pdf, p. 3"
