"""Weaviate (v4 client) implementation of the vector repository. Optional: ``pip install .[weaviate]``."""

from __future__ import annotations

import uuid
from typing import Any

from mortgage_rag.schemas.metadata import ChunkMetadata
from mortgage_rag.vectorstore.base import SearchFilter, VectorHit

_NS = uuid.UUID("6f1c2a52-8d0e-4c7b-9b55-1f9a3e1d2c40")


class WeaviateRepository:
    def __init__(self, url: str, collection: str, client: Any | None = None) -> None:
        if client is None:  # pragma: no cover - requires a running Weaviate
            from urllib.parse import urlparse

            import weaviate

            u = urlparse(url)
            client = weaviate.connect_to_local(host=u.hostname or "localhost", port=u.port or 8080)
        self.client = client
        name = collection.replace("_", " ").title().replace(" ", "")
        if not self.client.collections.exists(name):
            self.client.collections.create(name)  # vectors are supplied by us ("bring your own")
        self.col = self.client.collections.get(name)

    @staticmethod
    def _uuid(chunk_id: str) -> str:
        return str(uuid.uuid5(_NS, chunk_id))

    def upsert(self, ids: list[str], embeddings: list[list[float]], metadatas: list[ChunkMetadata]) -> None:
        with self.col.batch.dynamic() as batch:
            for cid, vec, meta in zip(ids, embeddings, metadatas, strict=True):
                batch.add_object(properties=meta.to_flat_dict(), vector=vec, uuid=self._uuid(cid))

    def _filters(self, flt: SearchFilter | None) -> Any:
        if flt is None or flt.is_empty():
            return None
        from weaviate.classes.query import Filter

        parts = []
        if flt.loan_file_ids:
            parts.append(Filter.by_property("loan_file_id").contains_any(list(flt.loan_file_ids)))
        if flt.document_types:
            parts.append(Filter.by_property("document_type").contains_any(list(flt.document_types)))
        if flt.document_ids:
            parts.append(Filter.by_property("document_id").contains_any(list(flt.document_ids)))
        return Filter.all_of(parts) if len(parts) > 1 else parts[0]

    def query(self, embedding: list[float], k: int, flt: SearchFilter | None = None) -> list[VectorHit]:
        from weaviate.classes.query import MetadataQuery

        res = self.col.query.near_vector(
            near_vector=embedding,
            limit=k,
            filters=self._filters(flt),
            return_metadata=MetadataQuery(distance=True),
        )
        return [
            VectorHit(o.properties["chunk_id"], 1.0 - float(o.metadata.distance or 0.0)) for o in res.objects
        ]

    def delete_document(self, document_id: str) -> None:
        from weaviate.classes.query import Filter

        self.col.data.delete_many(where=Filter.by_property("document_id").equal(document_id))

    def count(self) -> int:
        return int(self.col.aggregate.over_all(total_count=True).total_count or 0)
