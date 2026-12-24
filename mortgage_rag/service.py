"""RAG service: hybrid retrieval -> rerank -> confidence gate -> structured generation -> citation
verification -> query logging. Single entry point used by the UI, CLI, use cases and evaluation."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from mortgage_rag.config import Settings, get_settings
from mortgage_rag.embeddings import get_embeddings
from mortgage_rag.generation.citations import (
    CitationVerifier,
    EntailmentFn,
    lexical_entailment,
    llm_entailment,
    nli_entailment,
)
from mortgage_rag.generation.structured import invoke_structured
from mortgage_rag.llm.factory import get_chat_model
from mortgage_rag.llm.prompts import format_context, qa_prompt
from mortgage_rag.observability.query_log import QueryLogger
from mortgage_rag.retrieval.bm25 import BM25Index
from mortgage_rag.retrieval.hybrid import Candidate, HybridRetriever
from mortgage_rag.retrieval.rerank import Reranker, get_reranker
from mortgage_rag.schemas.answers import (
    NO_ANSWER_TEXT,
    AnswerResult,
    LatencyBreakdown,
    LLMAnswer,
    RetrievedChunkInfo,
    TokenUsage,
)
from mortgage_rag.schemas.metadata import ChunkMetadata
from mortgage_rag.store import Store
from mortgage_rag.vectorstore.base import SearchFilter, VectorRepository, get_vector_repository

LOAN_ID_RE = re.compile(r"\bLF-\d{3,}\b", re.I)


@dataclass
class RetrievalResult:
    candidates: list[Candidate]
    reranked: list[tuple[str, float]]
    chunks: dict[str, tuple[str, ChunkMetadata]]
    confidence: float
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    top: list[str] = field(default_factory=list)


def rerank_text(text: str, meta: ChunkMetadata) -> str:
    """Passage given to the reranker: document + section context, then the chunk text."""
    return f"Document: {meta.filename} ({meta.document_type.value}) | Section: {meta.section_title or '-'}\n{text}"


def scope_from_question(question: str) -> SearchFilter | None:
    ids = tuple(dict.fromkeys(m.upper() for m in LOAN_ID_RE.findall(question)))
    return SearchFilter(loan_file_ids=ids) if ids else None


class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: Store | None = None,
        vectors: VectorRepository | None = None,
        embeddings: Embeddings | None = None,
        reranker: Reranker | None = None,
        llm: BaseChatModel | None = None,
        entailment: EntailmentFn | None = None,
        query_logger: QueryLogger | None = None,
        enable_logging: bool = True,
    ) -> None:
        self.s = settings or get_settings()
        self.store = store or Store(self.s.db_path)
        self.vectors = vectors or get_vector_repository(self.s)
        self.embeddings = embeddings or get_embeddings(self.s)
        self.bm25 = BM25Index(self.store)
        self.retriever = HybridRetriever(
            self.vectors,
            self.embeddings,
            self.bm25,
            dense_k=self.s.dense_top_k,
            sparse_k=self.s.sparse_top_k,
            rrf_k=self.s.rrf_k,
        )
        self.reranker = reranker or get_reranker(self.s, self.bm25.idf, self.bm25.known)
        self.llm = llm or get_chat_model(self.s)
        if getattr(self.llm, "_llm_type", "") == "extractive" and getattr(self.llm, "idf", 0) is None:
            self.llm.idf = self.bm25.idf  # offline model: weight question words by corpus rarity
        self.verifier = CitationVerifier(
            self.s.citation_min_quote_score, entailment or self._default_entailment()
        )
        self.query_logger = query_logger or (QueryLogger(self.store, self.s) if enable_logging else None)

    def _default_entailment(self) -> EntailmentFn | None:
        mode = self.s.citation_entailment
        if mode == "llm":
            return llm_entailment(self.llm)
        if mode == "nli":
            return nli_entailment(self.s.nli_model)
        if mode == "lexical":
            return lexical_entailment
        return None

    @property
    def model_name(self) -> str:
        return f"{self.s.llm_provider}:{self.s.resolved_llm_model}"

    # ------------------------------------------------------------- retrieval
    def retrieve(
        self,
        question: str,
        flt: SearchFilter | None = None,
        *,
        use_dense: bool = True,
        use_sparse: bool = True,
        rerank: bool = True,
        top_k: int | None = None,
    ) -> RetrievalResult:
        top_k = top_k or self.s.final_top_k
        detected, search_q = self.detect_scope(question)
        flt = flt if flt is not None else detected
        question = search_q or question  # loan file ids scope the search; they are not search terms
        t0 = time.perf_counter()
        cands = self.retriever.retrieve(
            question, self.s.rerank_top_n, flt, use_dense=use_dense, use_sparse=use_sparse
        )
        chunks = self.store.get_chunks([c.chunk_id for c in cands])
        t1 = time.perf_counter()
        docs = []
        for c in cands:
            if c.chunk_id in chunks:
                text, meta = chunks[c.chunk_id]
                docs.append((c.chunk_id, rerank_text(text, meta)))
        if rerank:
            reranked = self.reranker.rerank(question, docs, top_k)
        else:
            reranked = [(cid, 1.0 / (1 + i)) for i, (cid, _) in enumerate(docs[:top_k])]
        t2 = time.perf_counter()
        conf = max((s for _, s in reranked), default=0.0) if rerank else (1.0 if reranked else 0.0)
        return RetrievalResult(
            cands,
            reranked,
            chunks,
            round(conf, 4),
            (t1 - t0) * 1000,
            (t2 - t1) * 1000,
            [cid for cid, _ in reranked],
        )

    # ---------------------------------------------------------------- answer
    def ask(
        self,
        question: str,
        *,
        flt: SearchFilter | None = None,
        session_id: str | None = None,
        top_k: int | None = None,
        log: bool = True,
    ) -> AnswerResult:
        t0 = time.perf_counter()
        qid = str(uuid.uuid4())
        eff = flt if flt is not None else self.detect_scope(question)[0]
        rr = self.retrieve(question, eff, top_k=top_k)
        result = AnswerResult(
            query_id=qid,
            question=question,
            answer=NO_ANSWER_TEXT,
            no_answer=True,
            confidence=rr.confidence,
            retrieved=[
                RetrievedChunkInfo(
                    chunk_id=c.chunk_id, score=round(c.rrf_score, 6), rank=i, source="hybrid_rrf"
                )
                for i, c in enumerate(rr.candidates, start=1)
            ],
            reranked=[
                RetrievedChunkInfo(chunk_id=cid, score=s, rank=i, source=self.reranker.name)
                for i, (cid, s) in enumerate(rr.reranked, start=1)
            ],
            model=self.model_name,
            prompt_version=self.s.prompt_version,
            latency=LatencyBreakdown(
                retrieval_ms=round(rr.retrieval_ms, 2), rerank_ms=round(rr.rerank_ms, 2)
            ),
        )
        scoped = bool(eff and eff.loan_file_ids)
        min_score = self.s.resolved_min_score_scoped if scoped else self.s.resolved_min_score
        top_chunks = {cid: rr.chunks[cid] for cid in rr.top if cid in rr.chunks}
        if not rr.reranked or rr.confidence < min_score:
            result.no_answer_reason = (
                f"retrieval confidence {rr.confidence:.2f} below "
                f"{'RETRIEVAL_MIN_SCORE_SCOPED' if scoped else 'RETRIEVAL_MIN_SCORE'} {min_score:.2f}"
            )
            return self._finish(result, t0, session_id, top_chunks, log, eff)

        blocks = [
            dict(
                chunk_id=cid,
                document_id=str(m.document_id),
                filename=m.filename,
                page_number=m.page_number,
                section_title=m.section_title,
                text=t,
            )
            for cid, (t, m) in top_chunks.items()
        ]
        tg = time.perf_counter()
        gen = invoke_structured(
            self.llm,
            qa_prompt,
            LLMAnswer,
            question=self._generation_question(question, eff),
            context=format_context(blocks),
        )
        result.latency.generation_ms = round((time.perf_counter() - tg) * 1000, 2)
        result.tokens = gen.tokens
        if gen.value is None:
            result.no_answer_reason = gen.error
            return self._finish(result, t0, session_id, top_chunks, log, eff)
        ans = gen.value
        if ans.insufficient_evidence or ans.answer.strip() == NO_ANSWER_TEXT or not ans.citations:
            result.no_answer_reason = (
                "model reported insufficient evidence" if ans.citations == [] else "no citations"
            )
            return self._finish(result, t0, session_id, top_chunks, log, eff)

        tv = time.perf_counter()
        verified = self.verifier.verify(ans.answer, ans.citations, top_chunks)
        result.latency.verification_ms = round((time.perf_counter() - tv) * 1000, 2)
        if self.s.citation_policy == "strip":
            verified = [c for c in verified if c.citation_verified]
        if not any(c.citation_verified for c in verified):
            result.citations = [] if self.s.citation_policy == "strip" else verified
            result.no_answer_reason = "no citation could be verified against the retrieved documents"
            return self._finish(result, t0, session_id, top_chunks, log, eff)
        result.answer, result.citations, result.no_answer = ans.answer, verified, False
        return self._finish(result, t0, session_id, top_chunks, log, eff)

    def _finish(
        self,
        r: AnswerResult,
        t0: float,
        session_id: str | None,
        chunks: dict[str, tuple[str, ChunkMetadata]],
        log: bool,
        scope: SearchFilter | None = None,
    ) -> AnswerResult:
        if r.no_answer:
            r.answer, r.citations = (
                NO_ANSWER_TEXT,
                [c for c in r.citations if self.s.citation_policy == "flag"],
            )
            r.scope_note = self.scope_note(scope)
        r.latency.total_ms = round((time.perf_counter() - t0) * 1000, 2)
        if log and self.query_logger is not None:
            self.query_logger.log(r, session_id, {cid: t for cid, (t, _) in chunks.items()})
        return r

    def detect_scope(self, question: str) -> tuple[SearchFilter | None, str]:
        """Loan file ids named in the question (LF-#### or any id in this workspace, e.g. MY-DOCS),
        and the question with those ids removed."""
        known = {d.loan_file_id for d in self.store.list_documents()}
        ids = [m.upper() for m in LOAN_ID_RE.findall(question)]
        cleaned = LOAN_ID_RE.sub(" ", question)
        for lf in sorted(known, key=len, reverse=True):
            pat = re.compile(rf"(?<![\w-]){re.escape(lf)}(?![\w-])", re.I)
            if pat.search(cleaned):
                ids.append(lf.upper())
                cleaned = pat.sub(" ", cleaned)
        ids = list(dict.fromkeys(ids))
        canon = {k.upper(): k for k in known}
        scope = SearchFilter(loan_file_ids=tuple(canon.get(i, i) for i in ids)) if ids else None
        return scope, " ".join(cleaned.split())

    @staticmethod
    def _generation_question(question: str, scope: SearchFilter | None) -> str:
        """Workspace ids like MY-DOCS only scope the search (already applied); drop them from the question
        the model sees so it is not asked to find the literal id in the passages. LF-#### ids are kept."""
        if not scope:
            return question
        for lf in scope.loan_file_ids:
            if not LOAN_ID_RE.fullmatch(lf):
                question = re.sub(
                    rf"\s*\b(?:for|in|from|of)?\s*(?<![\w-]){re.escape(lf)}(?![\w-])",
                    "",
                    question,
                    flags=re.I,
                )
        return " ".join(question.split())

    def scope_note(self, scope: SearchFilter | None = None) -> str:
        """Tell the user what the assistant can search: only the documents ingested into this index."""
        indexed = self.store.list_documents(status="indexed")
        files = sorted({d.loan_file_id for d in indexed})
        base = (
            f"I only search the documents that have been added to this workspace: {len(indexed)} indexed "
            f"document(s) across {len(files)} loan file(s). Add a document on the Ingest page (PDF, Word, "
            "text or image) to make it searchable."
        )
        if not scope or not scope.loan_file_ids:
            return base
        missing = [lf for lf in scope.loan_file_ids if lf not in files]
        notes = []
        for lf in missing:
            pending = [d for d in self.store.list_documents(loan_file_id=lf) if d.status != "indexed"]
            if pending:
                states = ", ".join(f"{d.filename} ({d.status})" for d in pending)
                notes.append(f"{lf} has documents that are not searchable yet: {states}.")
            else:
                notes.append(f"{lf} is not among the indexed loan files.")
        if not missing:
            notes.append(f"Searched only {', '.join(scope.loan_file_ids)}.")
        return " ".join(notes) + " " + base

    def feedback(self, query_id: str, rating: int, comment: str | None = None) -> None:
        if self.query_logger is None:
            raise RuntimeError("query logging is disabled")
        self.query_logger.feedback(query_id, rating, comment)


__all__ = ["RAGService", "RetrievalResult", "TokenUsage", "scope_from_question"]
