"""Use case 4: corpus-wide detection of balloon payment provisions, returned as a result table."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass

from pydantic import BaseModel

from mortgage_rag.generation.citations import quote_match_score
from mortgage_rag.generation.structured import invoke_structured
from mortgage_rag.llm.prompts import classify_prompt, format_context
from mortgage_rag.service import RAGService
from mortgage_rag.vectorstore.base import SearchFilter

QUERY = "balloon payment lump sum due at maturity payable in full"
GUIDE = """- has_balloon: the loan requires a large final lump-sum (balloon) payment before or at maturity (keywords: balloon payment of; payable in full on; balloon rider)
- no_balloon: payments fully amortize the loan or the balloon section says not applicable (keywords: not applicable; fully amortize; no lump-sum; does not provide for a balloon)"""


class _Label(BaseModel):
    label: str
    chunk_id: str = ""
    supporting_quote: str = ""


@dataclass
class BalloonRow:
    loan_file_id: str
    flagged: bool
    label: str
    balloon_amount: str | None
    due_date: str | None
    filename: str | None
    page_number: int | None
    section_title: str | None
    evidence: str
    citation_verified: bool
    retrieval_confidence: float


def _detect(svc: RAGService, loan_file_id: str) -> BalloonRow:
    rr = svc.retrieve(
        QUERY, SearchFilter(loan_file_ids=(loan_file_id,), document_types=("loan_agreement",)), top_k=4
    )
    chunks = {cid: rr.chunks[cid] for cid in rr.top if cid in rr.chunks}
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
    res = (
        invoke_structured(
            svc.llm,
            classify_prompt,
            _Label,
            dimension="balloon payment provision",
            guide=GUIDE,
            context=format_context(blocks),
        )
        if blocks
        else None
    )
    lab = res.value if res and res.value else _Label(label="unknown")
    hit = chunks.get(lab.chunk_id)
    verified = bool(hit) and quote_match_score(lab.supporting_quote, hit[0]) >= svc.s.citation_min_quote_score
    meta = hit[1] if hit else None
    quote = " ".join(lab.supporting_quote.split())
    # Amount/date: from the quote, else from the cited chunk's balloon sentence (deterministic, auditable).
    chunk_text = " ".join(hit[0].split()) if hit else ""
    amount = re.search(r"\$[\d,]+(?:\.\d{2})?", quote) or re.search(
        r"balloon payment of (?:approximately )?(\$[\d,]+(?:\.\d{2})?)", chunk_text
    )
    due = re.search(r"\d{4}-\d{2}-\d{2}", quote) or re.search(r"(\d{4}-\d{2}-\d{2})", chunk_text)
    flagged = lab.label == "has_balloon" and verified
    return BalloonRow(
        loan_file_id,
        flagged,
        lab.label if verified or lab.label == "unknown" else "unverified",
        amount.group(amount.lastindex or 0) if amount and flagged else None,
        due.group(due.lastindex or 0) if due and flagged else None,
        meta.filename if meta else None,
        meta.page_number if meta else None,
        meta.section_title if meta else None,
        quote,
        verified,
        rr.confidence,
    )


def flag_balloon_loans(svc: RAGService, loan_file_ids: list[str] | None = None) -> list[BalloonRow]:
    return [_detect(svc, lf) for lf in (loan_file_ids or svc.store.list_loan_files())]


def rows_to_csv(rows: list[BalloonRow]) -> str:
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(asdict(rows[0])))
        w.writeheader()
        w.writerows(asdict(r) for r in rows)
    return buf.getvalue()


def rows_to_markdown(rows: list[BalloonRow]) -> str:
    out = ["| Loan file | Balloon? | Amount | Due | Source | Verified |", "|---|---|---|---|---|---|"]
    for r in rows:
        src = f"{r.filename} p. {r.page_number}" if r.filename else "-"
        out.append(
            f"| {r.loan_file_id} | {'YES' if r.flagged else 'no'} | {r.balloon_amount or '-'} | "
            f"{r.due_date or '-'} | {src} | {'yes' if r.citation_verified else 'no'} |"
        )
    return "\n".join(out)
