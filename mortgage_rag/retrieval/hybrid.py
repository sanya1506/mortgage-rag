"""Hybrid retrieval: dense (vector) + sparse (BM25) merged with Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from mortgage_rag.retrieval.bm25 import BM25Index
from mortgage_rag.vectorstore.base import SearchFilter, VectorRepository


@dataclass
class Candidate:
    chunk_id: str
    rrf_score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float | None = None


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRetriever:
    def __init__(
        self,
        vectors: VectorRepository,
        embeddings: Embeddings,
        bm25: BM25Index,
        *,
        dense_k: int = 20,
        sparse_k: int = 20,
        rrf_k: int = 60,
    ) -> None:
        self.vectors, self.embeddings, self.bm25 = vectors, embeddings, bm25
        self.dense_k, self.sparse_k, self.rrf_k = dense_k, sparse_k, rrf_k

    def retrieve(
        self,
        query: str,
        top_n: int,
        flt: SearchFilter | None = None,
        *,
        use_dense: bool = True,
        use_sparse: bool = True,
    ) -> list[Candidate]:
        dense = self.vectors.query(self.embeddings.embed_query(query), self.dense_k, flt) if use_dense else []
        sparse = self.bm25.search(query, self.sparse_k, flt) if use_sparse else []
        d_rank = {h.chunk_id: i for i, h in enumerate(dense, start=1)}
        d_score = {h.chunk_id: h.score for h in dense}
        s_rank = {cid: i for i, (cid, _) in enumerate(sparse, start=1)}
        fused = reciprocal_rank_fusion([[h.chunk_id for h in dense], [cid for cid, _ in sparse]], self.rrf_k)
        return [
            Candidate(cid, score, d_rank.get(cid), s_rank.get(cid), d_score.get(cid))
            for cid, score in fused[:top_n]
        ]
