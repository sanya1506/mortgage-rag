"""Vector repository interface: ChromaDB (default) or Weaviate, chosen by ``VECTOR_DB``."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from mortgage_rag.config import Settings
from mortgage_rag.schemas.metadata import ChunkMetadata


@dataclass(frozen=True)
class VectorHit:
    chunk_id: str
    score: float  # cosine similarity (higher is better)


@dataclass(frozen=True)
class SearchFilter:
    loan_file_ids: tuple[str, ...] = ()
    document_types: tuple[str, ...] = ()
    document_ids: tuple[str, ...] = ()

    def is_empty(self) -> bool:
        return not (self.loan_file_ids or self.document_types or self.document_ids)

    def matches(self, meta: ChunkMetadata) -> bool:
        return (
            (not self.loan_file_ids or meta.loan_file_id in self.loan_file_ids)
            and (not self.document_types or meta.document_type.value in self.document_types)
            and (not self.document_ids or str(meta.document_id) in self.document_ids)
        )


class VectorRepository(Protocol):
    def upsert(
        self, ids: list[str], embeddings: list[list[float]], metadatas: list[ChunkMetadata]
    ) -> None: ...

    def query(self, embedding: list[float], k: int, flt: SearchFilter | None = None) -> list[VectorHit]: ...

    def delete_document(self, document_id: str) -> None: ...

    def count(self) -> int: ...


def collection_name(embedding_model: str) -> str:
    """Namespace collections by embedding model so vectors of different models never mix."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", embedding_model).strip("_").lower()
    return f"chunks_{slug}"[:60]


def where_clause(flt: SearchFilter | None) -> dict[str, Any] | None:
    if flt is None or flt.is_empty():
        return None
    conds: list[dict[str, Any]] = []
    if flt.loan_file_ids:
        conds.append({"loan_file_id": {"$in": list(flt.loan_file_ids)}})
    if flt.document_types:
        conds.append({"document_type": {"$in": list(flt.document_types)}})
    if flt.document_ids:
        conds.append({"document_id": {"$in": list(flt.document_ids)}})
    return conds[0] if len(conds) == 1 else {"$and": conds}


def get_vector_repository(settings: Settings) -> VectorRepository:
    if settings.vector_db == "weaviate":
        from mortgage_rag.vectorstore.weaviate_repo import WeaviateRepository

        return WeaviateRepository(settings.weaviate_url, collection_name(settings.resolved_embedding_model))
    from mortgage_rag.vectorstore.chroma_repo import ChromaRepository

    return ChromaRepository(settings.chroma_path, collection_name(settings.resolved_embedding_model))
