"""Use case 5: batch classification - mortgage type, loan status (LLM + citation), risk tier (rules)."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel

from mortgage_rag.generation.citations import quote_match_score
from mortgage_rag.generation.structured import invoke_structured
from mortgage_rag.llm.prompts import classify_prompt, format_context
from mortgage_rag.schemas.answers import VerifiedCitation
from mortgage_rag.service import RAGService
from mortgage_rag.usecases.balloon import _detect as detect_balloon
from mortgage_rag.usecases.fields import citation_from, extract_fields
from mortgage_rag.usecases.risk import risk_points, risk_tier
from mortgage_rag.vectorstore.base import SearchFilter

DIMENSIONS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "mortgage_type": (
        "loan program mortgage type fixed rate adjustable FHA VA jumbo balloon",
        ("loan_agreement",),
        """- balloon: balloon mortgage program (keywords: balloon mortgage)
- jumbo: jumbo / non-conforming loan (keywords: jumbo)
- fha: FHA-insured loan (keywords: fha-insured; fha)
- va: VA-guaranteed loan (keywords: va-guaranteed)
- arm: adjustable-rate mortgage (keywords: adjustable rate)
- conventional_fixed: conventional conforming fixed-rate loan (keywords: conventional conforming)""",
    ),
    "loan_status": (
        "loan servicing account status current delinquent default paid in full",
        ("respa",),
        """- default: loan in default / notice of default (keywords: in default)
- delinquent: payments past due (keywords: delinquent; days past due)
- paid_off: loan paid in full / satisfied (keywords: paid in full)
- current: all payments received as scheduled (keywords: current - all payments)""",
    ),
}


class _Label(BaseModel):
    label: str
    chunk_id: str = ""
    supporting_quote: str = ""


@dataclass
class Classification:
    label: str
    citation: VerifiedCitation | None = None
    reasons: list[str] = field(default_factory=list)


@dataclass
class LoanClassification:
    loan_file_id: str
    mortgage_type: Classification
    loan_status: Classification
    risk_tier: Classification


def classify_dimension(svc: RAGService, loan_file_id: str, dimension: str) -> Classification:
    query, doc_types, guide = DIMENSIONS[dimension]
    rr = svc.retrieve(query, SearchFilter(loan_file_ids=(loan_file_id,), document_types=doc_types), top_k=5)
    chunks = {cid: rr.chunks[cid] for cid in rr.top if cid in rr.chunks}
    if not chunks:
        return Classification("unknown", None, ["no evidence retrieved"])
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
        svc.llm, classify_prompt, _Label, dimension=dimension, guide=guide, context=format_context(blocks)
    )
    if res.value is None or res.value.label == "unknown":
        return Classification("unknown", None, [res.error or "model returned unknown"])
    hit = chunks.get(res.value.chunk_id)
    if hit is None or quote_match_score(res.value.supporting_quote, hit[0]) < svc.s.citation_min_quote_score:
        return Classification("unknown", None, ["classification evidence could not be verified"])
    allowed = {ln.split(":")[0].strip("- ").strip() for ln in guide.splitlines()}
    label = res.value.label if res.value.label in allowed else "unknown"
    return Classification(label, citation_from(hit[1], res.value.supporting_quote))


def classify_loan(svc: RAGService, loan_file_id: str) -> LoanClassification:
    mtype = classify_dimension(svc, loan_file_id, "mortgage_type")
    status = classify_dimension(svc, loan_file_id, "loan_status")
    f = extract_fields(svc, loan_file_id, ["credit_score", "ltv", "dti"])
    balloon = detect_balloon(svc, loan_file_id)
    credit = int(f["credit_score"].number) if f["credit_score"].number is not None else None
    args = (credit, f["ltv"].number, f["dti"].number, balloon.flagged, status.label)
    reasons = risk_points(*args) or ["no risk factors found"]
    missing = [k for k in ("credit_score", "ltv", "dti") if f[k].number is None]
    if missing:
        reasons.append(f"missing inputs: {', '.join(missing)}")
    cite = f["credit_score"].citation or f["ltv"].citation
    return LoanClassification(loan_file_id, mtype, status, Classification(risk_tier(*args), cite, reasons))


def classify_portfolio(svc: RAGService, loan_file_ids: list[str] | None = None) -> list[LoanClassification]:
    return [classify_loan(svc, lf) for lf in (loan_file_ids or svc.store.list_loan_files())]
