"""Post-generation citation verification (tracked separately from RAGAS).

A citation is verified when (a) its chunk_id was actually retrieved for this query, (b) its
supporting quote fuzzy-matches the chunk text, and (c) the chunk entails the claim it supports
(LLM-as-judge, NLI cross-encoder or lexical check, per CITATION_ENTAILMENT).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel
from rapidfuzz import fuzz

from mortgage_rag.generation.structured import invoke_structured
from mortgage_rag.llm.prompts import judge_prompt
from mortgage_rag.retrieval.text import split_sentences, terms
from mortgage_rag.schemas.answers import LLMCitation, VerifiedCitation
from mortgage_rag.schemas.metadata import ChunkMetadata

EntailmentFn = Callable[[str, str], bool | None]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def quote_match_score(quote: str, chunk_text: str) -> float:
    q, c = _norm(quote), _norm(chunk_text)
    if not q:
        return 0.0
    if q in c:
        return 100.0
    return float(fuzz.partial_ratio(q, c))


def claim_for_quote(answer: str, quote: str) -> str:
    """The answer sentence(s) a citation is meant to support: the one(s) closest to its quote."""
    sents = split_sentences(answer) or [answer]
    qt = set(terms(quote))
    scored = sorted(sents, key=lambda s: -len(qt & set(terms(s))) / (len(set(terms(s))) or 1))
    return scored[0]


def lexical_entailment(claim: str, evidence: str, threshold: float = 0.6) -> bool:
    ct = list(dict.fromkeys(terms(claim)))
    if not ct:
        return False
    et = set(terms(evidence))
    return sum(1 for t in ct if t in et) / len(ct) >= threshold


class _Judgement(BaseModel):
    entailed: bool
    reason: str = ""


def llm_entailment(model: BaseChatModel) -> EntailmentFn:
    def judge(claim: str, evidence: str) -> bool | None:
        res = invoke_structured(model, judge_prompt, _Judgement, claim=claim, evidence=evidence)
        return None if res.value is None else res.value.entailed

    return judge


def nli_entailment(model_name: str, encoder: object | None = None) -> EntailmentFn:
    if encoder is None:  # pragma: no cover - model download
        from sentence_transformers import CrossEncoder

        encoder = CrossEncoder(model_name)

    def judge(claim: str, evidence: str) -> bool | None:
        logits = encoder.predict([(evidence, claim)])[0]  # type: ignore[attr-defined]
        exps = [math.exp(float(x)) for x in logits]
        probs = [e / sum(exps) for e in exps]
        return probs[1] >= 0.5  # label order for nli-deberta: contradiction, entailment, neutral

    return judge


class CitationVerifier:
    def __init__(self, min_quote_score: float = 85.0, entailment: EntailmentFn | None = None) -> None:
        self.min_quote_score = min_quote_score
        self.entailment = entailment

    def verify(
        self, answer: str, citations: list[LLMCitation], retrieved: dict[str, tuple[str, ChunkMetadata]]
    ) -> list[VerifiedCitation]:
        out: list[VerifiedCitation] = []
        seen: set[tuple[str, str]] = set()
        for c in citations:
            key = (c.chunk_id, c.supporting_quote)
            if key in seen:
                continue
            seen.add(key)
            reasons: list[str] = []
            hit = retrieved.get(c.chunk_id)
            if hit is None:
                out.append(
                    VerifiedCitation(
                        chunk_id=c.chunk_id,
                        document_id=c.document_id or "",
                        filename=c.filename or "",
                        page_number=c.page_number or 0,
                        section_title=c.section_title,
                        supporting_quote=c.supporting_quote,
                        citation_verified=False,
                        retrieved=False,
                        quote_match_score=0.0,
                        entailed=None,
                        failure_reasons=["chunk_id was not retrieved for this query"],
                    )
                )
                continue
            text, meta = hit
            score = quote_match_score(c.supporting_quote, text)
            if score < self.min_quote_score:
                reasons.append(f"quote not found in chunk (match {score:.0f} < {self.min_quote_score:.0f})")
            entailed: bool | None = None
            if self.entailment is not None and not reasons:
                entailed = self.entailment(claim_for_quote(answer, c.supporting_quote), text)
                if entailed is False:
                    reasons.append("chunk does not entail the claim")
            if c.page_number is not None and c.page_number != meta.page_number:
                reasons.append(f"LLM page {c.page_number} corrected to {meta.page_number}")
            ok = not any(not r.startswith("LLM page") for r in reasons)
            out.append(
                VerifiedCitation(  # canonical metadata always comes from the chunk store
                    chunk_id=c.chunk_id,
                    document_id=str(meta.document_id),
                    filename=meta.filename,
                    page_number=meta.page_number,
                    section_title=meta.section_title,
                    supporting_quote=c.supporting_quote,
                    citation_verified=ok,
                    retrieved=True,
                    quote_match_score=round(score, 1),
                    entailed=entailed,
                    failure_reasons=reasons,
                )
            )
        return out
