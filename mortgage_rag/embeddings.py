"""Embedding providers behind LangChain's ``Embeddings`` interface (config switch)."""

from __future__ import annotations

import hashlib
import itertools
import math
import re

from langchain_core.embeddings import Embeddings

from mortgage_rag.config import Settings

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashEmbeddings(Embeddings):
    """Deterministic feature-hashing embeddings (unigrams + bigrams + char 4-grams).

    Offline/CI only: no downloads, no API keys. Captures lexical similarity, not semantics.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in itertools.pairwise(toks)]
        for t in toks:
            if len(t) > 5:
                feats.extend(t[i : i + 4] for i in range(len(t) - 3))
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class BGEEmbeddings(Embeddings):
    """BAAI/bge-large-en-v1.5 via sentence-transformers (local)."""

    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([self.QUERY_INSTRUCTION + text], normalize_embeddings=True)[0].tolist()


def get_embeddings(settings: Settings) -> Embeddings:
    model = settings.resolved_embedding_model
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model)
    if settings.embedding_provider == "bge":
        return BGEEmbeddings(model)
    return HashEmbeddings()
