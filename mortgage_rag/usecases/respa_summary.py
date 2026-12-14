"""Use case 2: map-reduce summarisation of RESPA disclosures across many loan files."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from mortgage_rag.generation.citations import CitationVerifier
from mortgage_rag.generation.structured import invoke_structured
from mortgage_rag.llm.prompts import format_context, reduce_prompt, summarize_prompt
from mortgage_rag.schemas.answers import LLMCitation, VerifiedCitation
from mortgage_rag.service import RAGService
from mortgage_rag.vectorstore.base import SearchFilter

DEFAULT_FOCUS = (
    "RESPA disclosures: servicing transfer, escrow account payments, affiliated business arrangements"
)


class _MapOut(BaseModel):
    summary: str = ""
    citations: list[LLMCitation] = Field(default_factory=list)


class _ReduceOut(BaseModel):
    summary: str


@dataclass
class FileSummary:
    loan_file_id: str
    summary: str
    citations: list[VerifiedCitation] = field(default_factory=list)
    error: str | None = None


@dataclass
class PortfolioSummary:
    focus: str
    portfolio_summary: str
    files: list[FileSummary]
    seconds: float

    def to_markdown(self) -> str:
        lines = [
            f"# RESPA disclosure summary ({len(self.files)} loan files)",
            "",
            self.portfolio_summary,
            "",
            "## Per loan file",
            "",
        ]
        for f in self.files:
            lines.append(f"### {f.loan_file_id}")
            lines.append(f.summary or "_No RESPA disclosures found._")
            for c in f.citations:
                lines.append(f"- {c.filename}, p. {c.page_number} ({c.section_title or '-'})")
            lines.append("")
        return "\n".join(lines)


def _map_one(svc: RAGService, loan_file_id: str, focus: str, k: int) -> FileSummary:
    rr = svc.retrieve(focus, SearchFilter(loan_file_ids=(loan_file_id,), document_types=("respa",)), top_k=k)
    chunks = {cid: rr.chunks[cid] for cid in rr.top if cid in rr.chunks}
    if not chunks:
        return FileSummary(loan_file_id, "")
    blocks = [
        dict(
            chunk_id=cid,
            document_id=str(m.document_id),
            filename=m.filename,
            page_number=m.page_number,
            section_title=m.section_title,
            text=t,
        )
        for cid, (t, m) in chunks.items()
    ]
    res = invoke_structured(
        svc.llm,
        summarize_prompt,
        _MapOut,
        focus=focus,
        loan_file_id=loan_file_id,
        context=format_context(blocks),
    )
    if res.value is None:
        return FileSummary(loan_file_id, "", error=res.error)
    verified = CitationVerifier(svc.s.citation_min_quote_score, None).verify(
        res.value.summary, res.value.citations, chunks
    )
    return FileSummary(loan_file_id, res.value.summary, [c for c in verified if c.citation_verified])


def summarize_respa(
    svc: RAGService,
    loan_file_ids: list[str] | None = None,
    *,
    focus: str = DEFAULT_FOCUS,
    per_file_k: int = 6,
    max_workers: int = 4,
) -> PortfolioSummary:
    t0 = time.perf_counter()
    ids = loan_file_ids or svc.store.list_loan_files()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        files = list(pool.map(lambda lf: _map_one(svc, lf, focus, per_file_k), ids))
    summaries = "\n".join(f"{f.loan_file_id}: {f.summary}" for f in files)
    red = invoke_structured(svc.llm, reduce_prompt, _ReduceOut, focus=focus, summaries=summaries)
    portfolio = red.value.summary if red.value else "Reduce step failed: " + (red.error or "")
    return PortfolioSummary(focus, portfolio, files, time.perf_counter() - t0)
