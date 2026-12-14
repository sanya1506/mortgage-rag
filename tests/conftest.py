from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

OFFLINE_ENV = {
    "LLM_PROVIDER": "extractive",
    "EMBEDDING_PROVIDER": "hash",
    "RERANKER": "lexical",
    "OCR_ENGINE": "none",
    "CITATION_ENTAILMENT": "lexical",
    "PII_HASH_SALT": "test-salt",
}
for _k, _v in OFFLINE_ENV.items():
    os.environ.setdefault(_k, _v)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    if not (CORPUS / "manifest.json").exists():
        from mortgage_rag.synthetic.corpus import generate_corpus

        generate_corpus(CORPUS)
    return CORPUS


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    from mortgage_rag.config import Settings, reset_settings_cache

    for k, v in OFFLINE_ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    reset_settings_cache()
    s = Settings()
    yield s
    reset_settings_cache()


@pytest.fixture(scope="session")
def indexed_dir(tmp_path_factory, corpus_dir):
    """A fully ingested copy of the sample corpus (offline providers), shared across tests."""
    from mortgage_rag.config import Settings
    from mortgage_rag.ingestion.pipeline import IngestionPipeline

    base = tmp_path_factory.mktemp("indexed")
    env = dict(OFFLINE_ENV, DATA_DIR=str(base / "index"), LOG_DIR=str(base / "logs"))
    s = Settings(**{k.lower(): v for k, v in env.items()})
    IngestionPipeline(s).ingest_path(corpus_dir)
    yield s
    shutil.rmtree(base, ignore_errors=True)
