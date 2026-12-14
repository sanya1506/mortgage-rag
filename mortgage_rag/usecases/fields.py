"""Grounded field extraction: retrieve -> deterministic pattern match on retrieved chunks -> LLM fallback.

Numbers (values, rates, scores) are pulled with patterns from the retrieved, cited text so that they are
exact and auditable; the LLM is only used when no pattern matches.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from mortgage_rag.retrieval.text import split_sentences
from mortgage_rag.schemas.answers import VerifiedCitation
from mortgage_rag.schemas.metadata import ChunkMetadata
from mortgage_rag.service import RAGService
from mortgage_rag.vectorstore.base import SearchFilter

MONEY = r"\$\s?([\d,]+(?:\.\d{2})?)"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    question: str
    doc_types: tuple[str, ...]
    patterns: tuple[str, ...]
    kind: str = "text"  # money | percent | int | text


FIELDS: dict[str, FieldSpec] = {
    s.name: s
    for s in [
        FieldSpec(
            "loan_amount",
            "Loan amount",
            "What is the principal loan amount the borrower promises to pay?",
            ("loan_agreement",),
            (rf"promises to pay U\.S\. {MONEY}",),
            "money",
        ),
        FieldSpec(
            "interest_rate",
            "Interest rate",
            "What is the interest rate?",
            ("loan_agreement",),
            (r"(?:fixed yearly rate|initial yearly rate) of ([\d.]+)%",),
            "percent",
        ),
        FieldSpec(
            "monthly_payment",
            "Monthly P&I payment",
            "What is the monthly principal and interest payment?",
            ("loan_agreement",),
            (rf"monthly payments of principal and interest of {MONEY}",),
            "money",
        ),
        FieldSpec(
            "maturity_date",
            "Maturity date",
            "What is the maturity date of the loan?",
            ("loan_agreement",),
            (r"If on (\d{4}-\d{2}-\d{2}) \(the \"Maturity Date\"\)",),
            "text",
        ),
        FieldSpec(
            "program",
            "Loan program",
            "What is the loan program?",
            ("loan_agreement",),
            (r"The loan program is: ([^.]+?)\.(?:\s|$)",),
            "text",
        ),
        FieldSpec(
            "lender",
            "Lender",
            "Who is the lender?",
            ("loan_agreement",),
            (r"and ([A-Z][^()]+?) \(\"Lender\"\)",),
            "text",
        ),
        FieldSpec(
            "servicer",
            "Servicer (after transfer)",
            "Who will service the loan after servicing transfer?",
            ("respa",),
            (r"transfer servicing of your mortgage loan to (.+?)\.?\s+You will be notified",),
            "text",
        ),
        FieldSpec(
            "appraised_value",
            "Appraised value",
            "What is the appraised value of the subject property?",
            ("appraisal",),
            (
                rf"APPRAISED VALUE OF SUBJECT PROPERTY:\s*{MONEY}",
                rf"market value of the subject property is {MONEY}",
                rf"Indicated Value by Sales Comparison Approach:\s*{MONEY}",
            ),
            "money",
        ),
        FieldSpec(
            "sale_price",
            "Sale (contract) price",
            "What is the contract sale price of the property?",
            ("appraisal", "loan_agreement"),
            (rf"Contract Price:\s*{MONEY}", rf"Purchase price per sales contract:\s*{MONEY}"),
            "money",
        ),
        FieldSpec(
            "credit_score",
            "Credit score",
            "What is the borrower's credit score?",
            ("loan_agreement",),
            (r"credit score:\s*(\d{3})",),
            "int",
        ),
        FieldSpec(
            "dti",
            "Debt-to-income ratio",
            "What is the debt-to-income ratio (DTI)?",
            ("loan_agreement",),
            (r"\(DTI\):\s*([\d.]+)%",),
            "percent",
        ),
        FieldSpec(
            "ltv",
            "Loan-to-value ratio",
            "What is the loan-to-value ratio (LTV)?",
            ("loan_agreement",),
            (r"\(LTV\):\s*([\d.]+)%",),
            "percent",
        ),
        FieldSpec(
            "escrow_monthly",
            "Monthly escrow",
            "What is the monthly escrow payment?",
            ("respa", "loan_agreement"),
            (rf"{MONEY} will go into your escrow account", rf"Escrow Items, initially {MONEY} per month"),
            "money",
        ),
        FieldSpec(
            "title_policy_amount",
            "Title policy amount",
            "What is the proposed title insurance policy amount?",
            ("title_insurance",),
            (rf"Proposed Policy Amount:\s*{MONEY}",),
            "money",
        ),
        FieldSpec(
            "account_status",
            "Account status",
            "What is the loan servicing account status?",
            ("respa",),
            (r"Account status as of [\d-]+:\s*([^.]+)\.",),
            "text",
        ),
    ]
}


@dataclass
class ExtractedField:
    name: str
    label: str
    value: str | None
    number: float | None = None
    citation: VerifiedCitation | None = None
    source: str = "none"  # pattern | llm | none
    confidence: float = 0.0
    alternatives: list[tuple[str, VerifiedCitation]] = field(default_factory=list)

    def display(self) -> str:
        return self.value if self.value is not None else "not found"


def _to_number(raw: str, kind: str) -> float | None:
    if kind not in {"money", "percent", "int"}:
        return None
    try:
        return float(raw.replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def _fmt(raw: str, kind: str) -> str:
    n = _to_number(raw, kind)
    if n is None:
        return raw.strip()
    return {"money": f"${n:,.2f}", "percent": f"{n:g}%", "int": f"{int(n)}"}[kind]


def citation_from(meta: ChunkMetadata, quote: str) -> VerifiedCitation:
    return VerifiedCitation(
        chunk_id=meta.chunk_id,
        document_id=str(meta.document_id),
        filename=meta.filename,
        page_number=meta.page_number,
        section_title=meta.section_title,
        supporting_quote=quote,
        citation_verified=True,
        retrieved=True,
        quote_match_score=100.0,
        entailed=True,
    )


def _sentence_with(text: str, start: int, end: int) -> str:
    for sent in split_sentences(text):
        if text[start:end].split()[0] in sent and " ".join(text[start:end].split()) in sent:
            return sent
    return " ".join(text[start:end].split())


def extract_field(
    svc: RAGService, loan_file_id: str, spec: FieldSpec, *, llm_fallback: bool = True
) -> ExtractedField:
    flt = SearchFilter(loan_file_ids=(loan_file_id,), document_types=spec.doc_types)
    rr = svc.retrieve(spec.question, flt, top_k=8)
    order = rr.top + [c.chunk_id for c in rr.candidates if c.chunk_id not in rr.top]
    scores = dict(rr.reranked)
    found: list[tuple[str, VerifiedCitation, float]] = []
    for cid in order:
        if cid not in rr.chunks:
            continue
        raw_text, meta = rr.chunks[cid]
        text = " ".join(raw_text.split())  # patterns match across PDF line breaks
        for pat in spec.patterns:
            for m in re.finditer(pat, text, re.S):
                quote = _sentence_with(text, m.start(), m.end())
                found.append((m.group(1), citation_from(meta, quote), scores.get(cid, 0.0)))
                break
            if found and found[-1][1].chunk_id == cid:
                break
    if found:
        raw, cite, score = found[0]
        alts = [(_fmt(r, spec.kind), c) for r, c, _ in found[1:] if c.chunk_id != cite.chunk_id]
        return ExtractedField(
            spec.name,
            spec.label,
            _fmt(raw, spec.kind),
            _to_number(raw, spec.kind),
            cite,
            "pattern",
            score,
            alts,
        )
    if llm_fallback:
        ans = svc.ask(spec.question, flt=flt, log=False)
        if not ans.no_answer and ans.citations:
            m = re.search(
                MONEY if spec.kind == "money" else r"([\d.,]+)" if spec.kind != "text" else r"(.+)",
                ans.answer,
            )
            raw = m.group(1) if m else ans.answer
            return ExtractedField(
                spec.name,
                spec.label,
                _fmt(raw, spec.kind),
                _to_number(raw, spec.kind),
                ans.citations[0],
                "llm",
                ans.confidence,
            )
    return ExtractedField(spec.name, spec.label, None)


def extract_fields(
    svc: RAGService, loan_file_id: str, names: list[str] | None = None
) -> dict[str, ExtractedField]:
    return {n: extract_field(svc, loan_file_id, FIELDS[n]) for n in (names or list(FIELDS))}
