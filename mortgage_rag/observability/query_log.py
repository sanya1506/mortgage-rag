"""Query logging: SQLite ``queries`` table + JSONL structured log, with PII redaction and retention."""

from __future__ import annotations

from typing import Any

from mortgage_rag.config import Settings
from mortgage_rag.observability.logs import json_file_logger
from mortgage_rag.observability.pii import PIIRedactor
from mortgage_rag.schemas.answers import AnswerResult
from mortgage_rag.store import Store, utcnow


class QueryLogger:
    def __init__(self, store: Store, settings: Settings) -> None:
        self.store, self.s = store, settings
        self.redactor = PIIRedactor(settings.pii_mode, settings.pii_hash_salt)
        self._n_terms = -1
        self.jsonl = json_file_logger("queries", settings.log_dir / "queries.jsonl")
        self.purge()

    def _refresh_names(self) -> None:
        terms = self.store.get_pii_terms()
        if len(terms) != self._n_terms:
            self.redactor.add_names(t for t, kind in terms if kind == "name")
            self._n_terms = len(terms)

    def redact(self, text: str | None) -> str | None:
        self._refresh_names()
        return self.redactor(text)

    def build_record(
        self, r: AnswerResult, session_id: str | None, chunk_texts: dict[str, str] | None = None
    ) -> dict[str, Any]:
        include_text = self.s.log_include_chunk_text
        payload: dict[str, Any] = {
            "query_id": r.query_id,
            "timestamp": utcnow().isoformat(),
            "session_id": session_id,
            "question": self.redact(r.question),
            "retrieved": [c.model_dump() for c in r.retrieved],
            "reranked": [c.model_dump() for c in r.reranked],
            "answer": self.redact(r.answer),
            "citations": [
                {
                    "chunk_id": c.chunk_id,
                    "document_id": c.document_id,
                    "filename": c.filename,
                    "page_number": c.page_number,
                    "section_title": c.section_title,
                    "citation_verified": c.citation_verified,
                    "retrieved": c.retrieved,
                    "quote_match_score": c.quote_match_score,
                    "entailed": c.entailed,
                    "failure_reasons": c.failure_reasons,
                    **({"supporting_quote": self.redact(c.supporting_quote)} if include_text else {}),
                }
                for c in r.citations
            ],
            "no_answer": r.no_answer,
            "no_answer_reason": r.no_answer_reason,
            "confidence": r.confidence,
            "model": r.model,
            "prompt_version": r.prompt_version,
            "latency_ms": r.latency.model_dump(),
            "tokens": r.tokens.model_dump(),
        }
        if include_text and chunk_texts:
            payload["chunk_texts"] = {k: self.redact(v) for k, v in chunk_texts.items()}
        return payload

    def log(
        self, r: AnswerResult, session_id: str | None = None, chunk_texts: dict[str, str] | None = None
    ) -> dict[str, Any]:
        rec = self.build_record(r, session_id, chunk_texts)
        self.store.insert_query(
            {
                "query_id": r.query_id,
                "ts": rec["timestamp"],
                "session_id": session_id,
                "question": rec["question"],
                "no_answer": r.no_answer,
                "confidence": r.confidence,
                "latency_total_ms": r.latency.total_ms,
                "model": r.model,
                "prompt_version": r.prompt_version,
                "payload": rec,
            }
        )
        self.jsonl.info("query", extra={"data": {"event": "query", **rec}})
        return rec

    def feedback(self, query_id: str, rating: int, comment: str | None = None) -> None:
        if self.store.get_query(query_id) is None:
            raise KeyError(f"unknown query_id {query_id}")
        red = self.redact(comment) if comment else None
        self.store.add_feedback(query_id, rating, red)
        self.jsonl.info(
            "feedback",
            extra={"data": {"event": "feedback", "query_id": query_id, "rating": rating, "comment": red}},
        )

    def purge(self) -> int:
        return self.store.purge_older_than(self.s.log_retention_days)
