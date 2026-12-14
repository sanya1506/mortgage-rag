import json

import pymupdf
import pytest

from mortgage_rag.service import RAGService
from mortgage_rag.usecases.balloon import flag_balloon_loans, rows_to_csv, rows_to_markdown
from mortgage_rag.usecases.classify import classify_dimension, classify_portfolio
from mortgage_rag.usecases.clause import clause_lookup
from mortgage_rag.usecases.compare import compare_appraisal_vs_sale
from mortgage_rag.usecases.fields import FIELDS, extract_field, extract_fields
from mortgage_rag.usecases.respa_summary import summarize_respa
from mortgage_rag.usecases.risk import risk_points, risk_tier
from mortgage_rag.usecases.summary_sheet import build_summary_sheet


@pytest.fixture(scope="module")
def svc(indexed_dir):
    return RAGService(indexed_dir, enable_logging=False)


@pytest.fixture(scope="module")
def truth(corpus_dir):
    return {
        x["loan_file_id"]: x for x in json.loads((corpus_dir / "manifest.json").read_text())["loan_files"]
    }


def test_uc1_clause_lookup(svc):
    r = clause_lookup(
        svc, "What is the prepayment penalty clause in this loan agreement?", loan_file_id="LF-1005"
    )
    assert not r.no_answer and "prepayment penalty" in r.answer.lower()
    assert all(c.filename == "LF-1005_loan_agreement.pdf" and c.citation_verified for c in r.citations)
    none = clause_lookup(svc, "What is the prepayment penalty clause?", loan_file_id="LF-1001")
    assert "without paying any prepayment charge" in none.answer or none.no_answer
    assert clause_lookup(svc, "What is the prepayment penalty clause?", document_type=None).citations


def test_uc2_respa_map_reduce(svc):
    rep = summarize_respa(svc)
    assert len(rep.files) == 12 and "12 of 12" in rep.portfolio_summary
    for f in rep.files:
        assert (
            f.summary
            and f.citations
            and all(c.filename.endswith("respa_disclosures.pdf") for c in f.citations)
        )
    md = rep.to_markdown()
    assert md.startswith("# RESPA disclosure summary (12 loan files)") and "LF-1007" in md
    empty = summarize_respa(svc, ["LF-9999"])
    assert empty.files[0].summary == "" and "_No RESPA" in empty.to_markdown()


@pytest.mark.parametrize("lf", ["LF-1001", "LF-1006", "LF-1010"])
def test_uc3_appraisal_vs_sale(svc, truth, lf):
    cmp = compare_appraisal_vs_sale(svc, lf)
    t = truth[lf]
    assert cmp.appraised.number == t["appraised_value"] and cmp.sale.number == t["sale_price"]
    assert cmp.difference == t["appraised_value"] - t["sale_price"]
    assert cmp.appraised.citation.filename == f"{lf}_appraisal_report.pdf"
    assert cmp.appraised.citation.page_number == t["pages"]["appraised_value"]["page"]
    expected = "BELOW" if cmp.difference < 0 else "equals" if cmp.difference == 0 else "exceeds"
    assert expected in cmp.finding and "| Appraised value |" in cmp.to_markdown()


def test_uc3_missing_evidence(svc):
    cmp = compare_appraisal_vs_sale(svc, "LF-9999")
    assert cmp.difference is None and "Insufficient evidence" in cmp.finding
    assert "not found" in cmp.to_markdown()


def test_uc4_balloon_flags(svc, truth):
    rows = flag_balloon_loans(svc)
    assert {r.loan_file_id for r in rows if r.flagged} == {k for k, v in truth.items() if v["has_balloon"]}
    for r in rows:
        assert r.citation_verified and r.filename.endswith("loan_agreement.pdf")
        if r.flagged:
            t = truth[r.loan_file_id]
            assert r.balloon_amount == f"${t['balloon_amount']:,.2f}" and r.due_date == t["balloon_due"]
            assert r.page_number == t["pages"]["balloon"]["page"]
    assert rows_to_csv(rows).startswith("loan_file_id,flagged") and "| LF-1006 | YES" in rows_to_markdown(
        rows
    )
    assert rows_to_csv([]) == ""


def test_uc5_classification(svc, truth):
    out = classify_portfolio(svc)
    for c in out:
        t = truth[c.loan_file_id]
        assert c.mortgage_type.label == t["mortgage_type"], c.loan_file_id
        assert c.loan_status.label == t["loan_status"], c.loan_file_id
        assert c.risk_tier.label == t["expected_risk_tier"], (c.loan_file_id, c.risk_tier.reasons)
        assert c.mortgage_type.citation and c.loan_status.citation.filename.endswith("respa_disclosures.pdf")
    assert classify_dimension(svc, "LF-9999", "loan_status").label == "unknown"


def test_risk_rules():
    assert risk_tier(800, 70, 30, False, "current") == "low"
    assert risk_tier(650, 90, 30, False, "current") == "medium"
    assert risk_tier(620, 97, 50, True, "current") == "high"
    assert risk_tier(None, None, None, False, "default") == "medium"
    assert "balloon payment" in risk_points(None, None, None, True, None)


def test_uc6_summary_sheet(svc, truth, tmp_path):
    sheet = build_summary_sheet(svc, "LF-1006")
    md = sheet.to_markdown()
    t = truth["LF-1006"]
    assert (
        f"${t['loan_amount']:,.2f}" in md
        and "| Mortgage type | balloon |" in md
        and "Yes:" in sheet.prepayment
    )
    assert "LF-1006_loan_agreement.pdf p.1" in md
    pdf = sheet.to_pdf(tmp_path / "s.pdf")
    with pymupdf.open(str(pdf)) as d:
        text = d[0].get_text()
    assert "LOAN SUMMARY SHEET - LF-1006" in text and "Risk tier" in text


def test_field_extraction_matches_manifest(svc, truth):
    numeric = {
        "loan_amount",
        "interest_rate",
        "monthly_payment",
        "credit_score",
        "dti",
        "ltv",
        "escrow_monthly",
        "title_policy_amount",
    }
    for lf in ("LF-1002", "LF-1009"):
        fs = extract_fields(svc, lf)
        for name in numeric:
            assert fs[name].number == pytest.approx(truth[lf][name]), (lf, name)
            assert fs[name].citation.citation_verified and fs[name].source == "pattern"
        assert fs["maturity_date"].value == truth[lf]["maturity_date"]
        assert fs["lender"].value == truth[lf]["lender"]


def test_field_llm_fallback_and_missing(svc):
    from dataclasses import replace

    spec = replace(FIELDS["interest_rate"], patterns=(r"zzz(\d)",))
    f = extract_field(svc, "LF-1003", spec)
    assert f.source == "llm" and f.citation is not None
    gone = extract_field(svc, "LF-9999", FIELDS["interest_rate"])
    assert gone.value is None and gone.display() == "not found"
