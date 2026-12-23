"""Structured LLM output and final answer models."""

from __future__ import annotations

from pydantic import BaseModel, Field

NO_ANSWER_TEXT = "I couldn't find sufficient evidence in the uploaded documents."


class LLMCitation(BaseModel):
    """A citation as emitted by the LLM (untrusted until verified)."""

    chunk_id: str
    document_id: str | None = None
    filename: str | None = None
    page_number: int | None = None
    section_title: str | None = None
    supporting_quote: str = ""


class LLMAnswer(BaseModel):
    """Structured output the LLM must return (JSON)."""

    answer: str
    citations: list[LLMCitation] = Field(default_factory=list)
    insufficient_evidence: bool = False


class VerifiedCitation(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    section_title: str | None = None
    supporting_quote: str
    citation_verified: bool
    retrieved: bool
    quote_match_score: float
    entailed: bool | None = None
    failure_reasons: list[str] = Field(default_factory=list)


class RetrievedChunkInfo(BaseModel):
    chunk_id: str
    score: float
    rank: int
    source: str = "hybrid"


class LatencyBreakdown(BaseModel):
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AnswerResult(BaseModel):
    query_id: str
    question: str
    answer: str
    citations: list[VerifiedCitation] = Field(default_factory=list)
    no_answer: bool = False
    no_answer_reason: str | None = None
    scope_note: str | None = None  # on refusals: which documents the assistant can search
    confidence: float = 0.0
    retrieved: list[RetrievedChunkInfo] = Field(default_factory=list)
    reranked: list[RetrievedChunkInfo] = Field(default_factory=list)
    model: str = ""
    prompt_version: str = ""
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    tokens: TokenUsage = Field(default_factory=TokenUsage)
