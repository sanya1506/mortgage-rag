"""Use case 3: cross-document comparison - appraisal value vs. sale (contract) price."""

from __future__ import annotations

from dataclasses import dataclass

from mortgage_rag.service import RAGService
from mortgage_rag.usecases.fields import FIELDS, ExtractedField, extract_field


@dataclass
class AppraisalComparison:
    loan_file_id: str
    appraised: ExtractedField
    sale: ExtractedField
    difference: float | None
    difference_pct: float | None
    finding: str
    inconsistencies: list[str]

    def to_markdown(self) -> str:
        def cite(f: ExtractedField) -> str:
            c = f.citation
            return f"{c.filename}, p. {c.page_number}" if c else "-"

        rows = [
            "| Item | Value | Source |",
            "|---|---|---|",
            f"| Appraised value | {self.appraised.display()} | {cite(self.appraised)} |",
            f"| Sale (contract) price | {self.sale.display()} | {cite(self.sale)} |",
        ]
        if self.difference is not None:
            rows.append(
                f"| Difference (appraised - sale) | ${self.difference:,.2f} ({self.difference_pct:+.2f}%) | computed |"
            )
        out = [
            f"## Appraisal vs. sale price - {self.loan_file_id}",
            "",
            *rows,
            "",
            f"**Finding:** {self.finding}",
        ]
        out += [f"- Inconsistency: {i}" for i in self.inconsistencies]
        return "\n".join(out)


def compare_appraisal_vs_sale(svc: RAGService, loan_file_id: str) -> AppraisalComparison:
    appraised = extract_field(svc, loan_file_id, FIELDS["appraised_value"])
    sale = extract_field(svc, loan_file_id, FIELDS["sale_price"])
    inconsistencies = [
        f"sale price {alt} in {c.filename} p. {c.page_number} differs from {sale.value}"
        for alt, c in sale.alternatives
        if alt != sale.value
    ]
    if appraised.number is None or sale.number is None:
        missing = [f.label for f in (appraised, sale) if f.number is None]
        return AppraisalComparison(
            loan_file_id,
            appraised,
            sale,
            None,
            None,
            f"Insufficient evidence: could not find {', '.join(missing)} in the documents.",
            inconsistencies,
        )
    diff = appraised.number - sale.number
    pct = diff / sale.number * 100
    if diff < 0:
        finding = (
            f"Appraisal gap: appraised value is ${-diff:,.2f} ({-pct:.2f}%) BELOW the contract price; "
            "LTV should be based on the lower appraised value and the gap must be covered or renegotiated."
        )
    elif diff == 0:
        finding = "Appraised value equals the contract price."
    else:
        finding = f"Appraised value exceeds the contract price by ${diff:,.2f} ({pct:.2f}%)."
    return AppraisalComparison(
        loan_file_id, appraised, sale, round(diff, 2), round(pct, 2), finding, inconsistencies
    )
