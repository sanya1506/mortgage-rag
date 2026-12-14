"""Section-aware chunking.

Pages are first cut at detected section headings (section boundaries are never crossed), then each
section block is split with LangChain's RecursiveCharacterTextSplitter (paragraphs -> lines ->
sentences -> words). Chunks never cross pages, so every chunk maps to exactly one page.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter

from mortgage_rag.ingestion.loader import PageText
from mortgage_rag.schemas.metadata import ChunkMetadata, DocumentType, make_chunk_id

SEPARATORS = ["\n\n", "\n", ". ", "; ", ", ", " ", ""]


@dataclass
class Chunk:
    text: str
    metadata: ChunkMetadata

    def index_text(self) -> str:
        """Text used for embedding / BM25: section title gives the chunk its context."""
        sec = self.metadata.section_title
        return f"{sec}\n{self.text}" if sec and not self.text.startswith(sec) else self.text


class SectionAwareChunker:
    def __init__(self, chunk_size: int = 900, chunk_overlap: int = 120) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=SEPARATORS,
            keep_separator="end",
            add_start_index=True,
            strip_whitespace=True,
        )

    @staticmethod
    def sections(page: PageText, carried_title: str | None) -> list[tuple[int, int, str | None]]:
        """(start, end, title) spans of a page, cut at headings; leading text keeps the carried title."""
        spans: list[tuple[int, int, str | None]] = []
        cuts = sorted(page.headings)
        start, title = 0, carried_title
        for off, head in cuts:
            if off > start and page.text[start:off].strip():
                spans.append((start, off, title))
            start, title = off, head
        if page.text[start:].strip():
            spans.append((start, len(page.text), title))
        return spans

    def chunk_document(
        self,
        pages: list[PageText],
        *,
        document_id: uuid.UUID,
        loan_file_id: str,
        filename: str,
        document_type: DocumentType,
        upload_timestamp: datetime,
        embedding_model: str,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        title: str | None = None
        for page in pages:
            idx = 0
            for s_start, s_end, s_title in self.sections(page, title):
                segment = page.text[s_start:s_end]
                for doc in self.splitter.create_documents([segment]):
                    text = doc.page_content
                    local = doc.metadata.get("start_index", -1)
                    if local < 0:
                        local = segment.find(text)
                    char_start = s_start + max(local, 0)
                    meta = ChunkMetadata.validate_strict(
                        dict(
                            document_id=document_id,
                            loan_file_id=loan_file_id,
                            filename=filename,
                            document_type=document_type,
                            upload_timestamp=upload_timestamp,
                            chunk_id=make_chunk_id(document_id, page.page_number, idx),
                            chunk_index=idx,
                            page_number=page.page_number,
                            section_title=s_title,
                            char_start=char_start,
                            char_end=char_start + len(text),
                            source_type=page.source_type,
                            ocr_confidence=page.ocr_confidence,
                            embedding_model=embedding_model,
                        )
                    )
                    chunks.append(Chunk(text, meta))
                    idx += 1
                title = s_title
        return chunks
