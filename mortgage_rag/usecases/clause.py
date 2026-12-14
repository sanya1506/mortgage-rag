"""Use case 1: single-document clause lookup (e.g. prepayment penalty)."""

from __future__ import annotations

from mortgage_rag.schemas.answers import AnswerResult
from mortgage_rag.service import RAGService
from mortgage_rag.vectorstore.base import SearchFilter


def clause_lookup(
    svc: RAGService,
    question: str,
    *,
    loan_file_id: str | None = None,
    document_id: str | None = None,
    document_type: str | None = "loan_agreement",
    session_id: str | None = None,
) -> AnswerResult:
    flt = SearchFilter(
        loan_file_ids=(loan_file_id,) if loan_file_id else (),
        document_types=(document_type,) if document_type else (),
        document_ids=(document_id,) if document_id else (),
    )
    return svc.ask(question, flt=None if flt.is_empty() else flt, session_id=session_id)
