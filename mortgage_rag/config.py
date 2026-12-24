"""Runtime configuration. Read from environment variables only (no config files, no secrets in code)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "ollama", "gemini", "extractive"]
EmbeddingProvider = Literal["openai", "bge", "hash"]
RerankerName = Literal["cohere", "cross_encoder", "lexical", "none"]
VectorDBName = Literal["chroma", "weaviate"]
OCREngineName = Literal["auto", "rapidocr", "tesseract", "textract", "none"]

DEFAULT_EMBEDDING_MODELS: dict[str, str] = {
    "openai": "text-embedding-ada-002",
    "bge": "BAAI/bge-large-en-v1.5",
    "hash": "hash-384-v1",
}
DEFAULT_LLM_MODELS: dict[str, str] = {
    "openai": "gpt-4-turbo",
    "ollama": "llama3",
    "gemini": "gemini-pro",
    "extractive": "extractive-v1",
}

DEFAULT_MIN_SCORES: dict[str, float] = {"cohere": 0.30, "cross_encoder": 0.40, "lexical": 0.60, "none": 0.0}
# Scoped searches (one loan file): filled in from upload-benchmark calibration; others use DEFAULT_MIN_SCORES.
DEFAULT_MIN_SCORES_SCOPED: dict[str, float] = {"lexical": 0.45}
# OCR quality gate (page, document). RapidOCR's word-level confidence is ~0.80 on clean scans and
# 0-0.70 on failed ones (measured with degraded scans in the upload benchmark).
OCR_GATE_DEFAULTS: dict[str, tuple[float, float]] = {"rapidocr": (0.65, 0.75), "default": (0.70, 0.80)}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="", case_sensitive=False, extra="ignore")

    # Providers
    llm_provider: LLMProvider = "openai"
    llm_model: str | None = None
    llm_temperature: float = 0.0
    ollama_base_url: str = "http://localhost:11434"
    embedding_provider: EmbeddingProvider = "openai"
    embedding_model: str | None = None
    vector_db: VectorDBName = "chroma"
    weaviate_url: str = "http://localhost:8080"
    reranker: RerankerName = "cohere"
    cohere_rerank_model: str = "rerank-english-v3.0"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"

    # Storage
    data_dir: Path = Path("data/index")
    log_dir: Path = Path("data/logs")

    # OCR quality gate
    ocr_engine: OCREngineName = "auto"
    max_upload_mb: int = Field(50, ge=1)
    # Unset: per-engine defaults (engines report confidence on different scales; see OCR_GATE_DEFAULTS)
    ocr_min_page_conf: float | None = Field(None, ge=0, le=1)
    ocr_min_doc_conf: float | None = Field(None, ge=0, le=1)
    native_text_min_chars: int = 40
    # Table extraction: pdfplumber (default) | none (skip tables, faster ingestion)
    table_extractor: Literal["pdfplumber", "none"] = "pdfplumber"

    # Chunking / retrieval
    chunk_size: int = 900
    chunk_overlap: int = 120
    dense_top_k: int = 20
    sparse_top_k: int = 20
    rrf_k: int = 60
    rerank_top_n: int = 20
    final_top_k: int = 5
    # None -> per-reranker default (scores are normalised to [0,1] but distributions differ)
    retrieval_min_score: float | None = Field(None, ge=0, le=1)
    # Threshold when the search is limited to named loan files (e.g. the document just uploaded). Unset:
    # per-reranker default calibrated with the upload benchmark (see eval/upload_bench).
    retrieval_min_score_scoped: float | None = Field(None, ge=0, le=1)

    # Citations
    citation_policy: Literal["strip", "flag"] = "strip"
    citation_min_quote_score: float = 85.0
    citation_entailment: Literal["llm", "nli", "lexical", "off"] = "llm"

    # Logging / privacy
    log_include_chunk_text: bool = False
    pii_mode: Literal["hash", "redact"] = "hash"
    pii_hash_salt: str = "change-me"
    log_retention_days: int = 90
    prompt_version: str = "qa-v1"

    @property
    def resolved_llm_model(self) -> str:
        return self.llm_model or DEFAULT_LLM_MODELS[self.llm_provider]

    @property
    def resolved_embedding_model(self) -> str:
        return self.embedding_model or DEFAULT_EMBEDDING_MODELS[self.embedding_provider]

    @property
    def resolved_min_score(self) -> float:
        if self.retrieval_min_score is not None:
            return self.retrieval_min_score
        return DEFAULT_MIN_SCORES[self.reranker]

    @property
    def resolved_min_score_scoped(self) -> float:
        if self.retrieval_min_score_scoped is not None:
            return self.retrieval_min_score_scoped
        if self.retrieval_min_score is not None:
            return self.retrieval_min_score
        return DEFAULT_MIN_SCORES_SCOPED.get(self.reranker, DEFAULT_MIN_SCORES[self.reranker])

    def ocr_gate(self, engine: str) -> tuple[float, float]:
        """(min page confidence, min document confidence) for an OCR engine."""
        page, doc = OCR_GATE_DEFAULTS.get(engine, OCR_GATE_DEFAULTS["default"])
        return (
            self.ocr_min_page_conf if self.ocr_min_page_conf is not None else page,
            self.ocr_min_doc_conf if self.ocr_min_doc_conf is not None else doc,
        )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.db"

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
