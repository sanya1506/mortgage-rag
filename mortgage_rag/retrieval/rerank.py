"""Rerankers. All return scores normalised to [0, 1] so a single confidence floor can be applied."""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Callable
from typing import Protocol

from mortgage_rag.config import Settings
from mortgage_rag.retrieval.text import expand, has_term, query_terms, terms


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, docs: list[tuple[str, str]], top_k: int) -> list[tuple[str, float]]:
        """docs: (chunk_id, text). Returns (chunk_id, score in [0,1]) best-first, at most top_k."""
        ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class CohereReranker:
    name = "cohere"

    def __init__(self, model: str, client: object | None = None) -> None:
        if client is None:  # pragma: no cover - network
            import cohere

            client = cohere.ClientV2(api_key=os.environ.get("COHERE_API_KEY"))
        self.client, self.model = client, model

    def rerank(self, query: str, docs: list[tuple[str, str]], top_k: int) -> list[tuple[str, float]]:
        if not docs:
            return []
        res = self.client.rerank(model=self.model, query=query, documents=[t for _, t in docs], top_n=top_k)  # type: ignore[attr-defined]
        return [(docs[r.index][0], float(r.relevance_score)) for r in res.results]


class CrossEncoderReranker:
    name = "cross_encoder"

    def __init__(self, model: str, encoder: object | None = None) -> None:
        if encoder is None:  # pragma: no cover - model download
            from sentence_transformers import CrossEncoder

            encoder = CrossEncoder(model)
        self.encoder = encoder

    def rerank(self, query: str, docs: list[tuple[str, str]], top_k: int) -> list[tuple[str, float]]:
        if not docs:
            return []
        logits = self.encoder.predict([(query, t) for _, t in docs])  # type: ignore[attr-defined]
        scored = [(cid, _sigmoid(float(s))) for (cid, _), s in zip(docs, logits, strict=True)]
        return sorted(scored, key=lambda x: -x[1])[:top_k]


class LexicalReranker:
    """Offline reranker: IDF-weighted coverage of query terms + bigram bonus. Deterministic."""

    name = "lexical"

    def __init__(
        self, idf: Callable[[str], float] | None = None, known: Callable[[str], bool] | None = None
    ) -> None:
        self.idf = idf or (lambda t: 1.0)
        self.known = known or (lambda t: True)

    def weight(self, term: str) -> float:
        if not self.known(term) and any(self.known(x) for x in expand(term) - {term}):
            term = next(x for x in expand(term) if self.known(x))  # unseen word with a known synonym
        # Terms absent from the whole corpus are strong evidence the question is out of scope.
        w = max(self.idf(term), 0.05)
        return w if self.known(term) else 2.0 * w

    def _weights(self, query: str) -> dict[str, float]:
        return {t: self.weight(t) for t in query_terms(query)}

    def score(self, query: str, text: str, weights: dict[str, float] | None = None) -> float:
        weights = weights if weights is not None else self._weights(query)
        if not weights:
            return 0.0
        q = list(weights)
        toks = terms(text)
        tset = set(toks)
        coverage = sum(w if t in tset else 0.8 * w for t, w in weights.items() if has_term(t, tset)) / sum(
            weights.values()
        )
        qb = set(itertools.pairwise(q))
        bigram = len(qb & set(itertools.pairwise(toks))) / len(qb) if qb else coverage
        return round(min(1.0, 0.85 * coverage + 0.15 * bigram), 4)

    def rerank(self, query: str, docs: list[tuple[str, str]], top_k: int) -> list[tuple[str, float]]:
        weights = self._weights(query)
        scored = [(cid, self.score(query, t, weights)) for cid, t in docs]
        return sorted(scored, key=lambda x: -x[1])[:top_k]


class PassthroughReranker:
    """No reranking: keeps fused order; scores decay by rank (confidence gate effectively disabled)."""

    name = "none"

    def rerank(self, query: str, docs: list[tuple[str, str]], top_k: int) -> list[tuple[str, float]]:
        return [(cid, round(1.0 / (1 + i), 4)) for i, (cid, _) in enumerate(docs[:top_k])]


def get_reranker(
    settings: Settings, idf: Callable[[str], float] | None = None, known: Callable[[str], bool] | None = None
) -> Reranker:
    if settings.reranker == "cohere":
        return CohereReranker(settings.cohere_rerank_model)
    if settings.reranker == "cross_encoder":
        return CrossEncoderReranker(settings.cross_encoder_model)
    if settings.reranker == "lexical":
        return LexicalReranker(idf, known)
    return PassthroughReranker()
