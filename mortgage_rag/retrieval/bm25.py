"""Sparse retrieval: BM25 over the chunk store, rebuilt lazily when the indexed corpus changes."""

from __future__ import annotations

import math
import threading

from rank_bm25 import BM25Okapi

from mortgage_rag.retrieval.text import terms
from mortgage_rag.schemas.metadata import ChunkMetadata
from mortgage_rag.store import Store
from mortgage_rag.vectorstore.base import SearchFilter


class BM25Index:
    def __init__(self, store: Store) -> None:
        self.store = store
        self._lock = threading.Lock()
        self._version: str | None = None
        self._ids: list[str] = []
        self._metas: list[ChunkMetadata] = []
        self._bm25: BM25Okapi | None = None
        self._df: dict[str, int] = {}

    def _ensure(self) -> None:
        version = self.store.index_version()
        if version == self._version:
            return
        with self._lock:
            if version == self._version:
                return
            rows = self.store.iter_chunks()
            corpus = []
            df: dict[str, int] = {}
            for _, text, meta in rows:
                toks = terms(f"{meta.section_title or ''}\n{text}")
                corpus.append(toks or ["_empty_"])
                for t in set(toks):
                    df[t] = df.get(t, 0) + 1
            self._ids = [r[0] for r in rows]
            self._metas = [r[2] for r in rows]
            self._bm25 = BM25Okapi(corpus) if corpus else None
            self._df = df
            self._version = version

    @property
    def size(self) -> int:
        self._ensure()
        return len(self._ids)

    def idf(self, term: str) -> float:
        """Smoothed IDF; terms unseen in the corpus get the maximum IDF. Uses the last built index."""
        if self._version is None:
            self._ensure()
        n = max(len(self._ids), 1)
        return math.log((n + 1) / (self._df.get(term, 0) + 0.5))

    def known(self, term: str) -> bool:
        if self._version is None:
            self._ensure()
        return term in self._df

    def search(self, query: str, k: int, flt: SearchFilter | None = None) -> list[tuple[str, float]]:
        self._ensure()
        if self._bm25 is None:
            return []
        q = terms(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        idx = [
            i for i in range(len(self._ids)) if (flt is None or flt.matches(self._metas[i])) and scores[i] > 0
        ]
        idx.sort(key=lambda i: -scores[i])
        return [(self._ids[i], float(scores[i])) for i in idx[:k]]
