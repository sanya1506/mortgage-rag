"""Use case 6: auto-generated loan summary sheet (Markdown and PDF), every value cited."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mortgage_rag.service import RAGService
from mortgage_rag.synthetic.pdfwriter import FlowPDF
from mortgage_rag.usecases.balloon import BalloonRow
from mortgage_rag.usecases.balloon import _detect as detect_balloon
from mortgage_rag.usecases.classify import LoanClassification, classify_loan
from mortgage_rag.usecases.compare import AppraisalComparison, compare_appraisal_vs_sale
from mortgage_rag.usecases.fields import ExtractedField, extract_fields
from mortgage_rag.vectorstore.base import SearchFilter

SHEET_FIELDS = [
    "program",
    "lender",
    "servicer",
    "loan_amount",
    "interest_rate",
    "monthly_payment",
    "maturity_date",
    "escrow_monthly",
    "credit_score",
    "dti",
    "ltv",
    "title_policy_amount",
    "account_status",
]


@dataclass
class LoanSummarySheet:
    loan_file_id: str
    fields: dict[str, ExtractedField]
    classification: LoanClassification
    comparison: AppraisalComparison
    balloon: BalloonRow
    prepayment: str
    prepayment_source: str
    documents: list[str]

    def _rows(self) -> list[tuple[str, str, str]]:
        def src(f: ExtractedField) -> str:
            c = f.citation
            return f"{c.filename} p.{c.page_number}" if c else "-"

        rows = [(f.label, f.display(), src(f)) for f in self.fields.values()]
        c = self.classification
        rows += [
            ("Mortgage type", c.mortgage_type.label, src_c(c.mortgage_type.citation)),
            ("Loan status", c.loan_status.label, src_c(c.loan_status.citation)),
            ("Risk tier", f"{c.risk_tier.label} ({'; '.join(c.risk_tier.reasons)})", "rules"),
            ("Appraised value", self.comparison.appraised.display(), src(self.comparison.appraised)),
            ("Sale price", self.comparison.sale.display(), src(self.comparison.sale)),
            (
                "Balloon payment",
                f"{'YES ' + (self.balloon.balloon_amount or '') + ' due ' + (self.balloon.due_date or '') if self.balloon.flagged else 'No'}",
                f"{self.balloon.filename} p.{self.balloon.page_number}" if self.balloon.filename else "-",
            ),
            ("Prepayment penalty", self.prepayment, self.prepayment_source),
        ]
        return rows

    def to_markdown(self) -> str:
        out = [
            f"# Loan Summary Sheet - {self.loan_file_id}",
            "",
            "_Auto-generated from the loan file. Every value cites its source page; verify before relying on it._",
            "",
            "| Field | Value | Source |",
            "|---|---|---|",
        ]
        out += [f"| {a} | {b} | {c} |" for a, b, c in self._rows()]
        out += ["", f"**Appraisal check:** {self.comparison.finding}", "", "**Documents in file:**"]
        out += [f"- {d}" for d in self.documents]
        return "\n".join(out)

    def to_pdf(self, path: Path) -> Path:
        pdf = FlowPDF(footer=f"Loan Summary Sheet - {self.loan_file_id} - auto-generated")
        pdf.title(f"LOAN SUMMARY SHEET - {self.loan_file_id}")
        pdf.para(
            "Auto-generated from the loan file. Every value cites its source page; verify before relying on it.",
            8.5,
        )
        rows = [["Field", "Value", "Source"]] + [[a, b[:70], c] for a, b, c in self._rows()]
        pdf.table(rows, [130, 250, 124])
        pdf.heading("APPRAISAL CHECK")
        pdf.para(self.comparison.finding)
        pdf.heading("DOCUMENTS IN FILE")
        pdf.para("\n".join(self.documents))
        pdf.save(path)
        return path


def src_c(c: object | None) -> str:
    return f"{c.filename} p.{c.page_number}" if c is not None else "-"  # type: ignore[attr-defined]


def build_summary_sheet(svc: RAGService, loan_file_id: str) -> LoanSummarySheet:
    fields = extract_fields(svc, loan_file_id, SHEET_FIELDS)
    prepay = svc.ask(
        "What does the loan agreement say about prepayment and any prepayment penalty?",
        flt=SearchFilter(loan_file_ids=(loan_file_id,), document_types=("loan_agreement",)),
        log=False,
    )
    if prepay.no_answer:
        pp_text, pp_src = "Not found", "-"
    else:
        lowered = prepay.answer.lower()
        has = "penalty equal to" in lowered or (
            "prepayment penalty" in lowered and "without paying" not in lowered
        )
        pp_text = ("Yes: " if has else "No: ") + prepay.answer[:160]
        pp_src = src_c(prepay.citations[0])
    docs = [d.filename for d in svc.store.list_documents(loan_file_id=loan_file_id)]
    return LoanSummarySheet(
        loan_file_id,
        fields,
        classify_loan(svc, loan_file_id),
        compare_appraisal_vs_sale(svc, loan_file_id),
        detect_balloon(svc, loan_file_id),
        pp_text,
        pp_src,
        docs,
    )
