"""ChromaDB implementation of the vector repository."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from mortgage_rag.schemas.metadata import ChunkMetadata
from mortgage_rag.vectorstore.base import SearchFilter, VectorHit, where_clause


class ChromaRepository:
    def __init__(self, path: Path, collection: str) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=True)
        )
        self.collection = self.client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    def upsert(self, ids: list[str], embeddings: list[list[float]], metadatas: list[ChunkMetadata]) -> None:
        for i in range(0, len(ids), 1000):
            self.collection.upsert(
                ids=ids[i : i + 1000],
                embeddings=embeddings[i : i + 1000],
                metadatas=[m.to_flat_dict() for m in metadatas[i : i + 1000]],
            )

    def query(self, embedding: list[float], k: int, flt: SearchFilter | None = None) -> list[VectorHit]:
        n = self.collection.count()
        if n == 0:
            return []
        res = self.collection.query(
            query_embeddings=[embedding], n_results=min(k, n), where=where_clause(flt), include=["distances"]
        )
        ids = res["ids"][0]
        dists = (res.get("distances") or [[]])[0]
        return [VectorHit(cid, 1.0 - float(d)) for cid, d in zip(ids, dists, strict=True)]

    def delete_document(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return int(self.collection.count())
