"""End-to-end Q&A behaviour, including the required no-answer cases (C) and citation checks (D)."""

import json

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from mortgage_rag.schemas.answers import NO_ANSWER_TEXT
from mortgage_rag.service import RAGService


@pytest.fixture(scope="module")
def svc(indexed_dir):
    return RAGService(indexed_dir)


@pytest.mark.parametrize(
    ("question", "file", "page_key", "needle"),
    [
        (
            "What is the prepayment penalty clause in the loan agreement for LF-1002?",
            "LF-1002_loan_agreement.pdf",
            "prepayment",
            "three percent (3%)",
        ),
        (
            "What is the appraised value of the subject property in LF-1004?",
            "LF-1004_appraisal_report.pdf",
            "appraised_value",
            "$788,000.00",
        ),
        ("What is the account status of LF-1004?", "LF-1004_respa_disclosures.pdf", "status", "Delinquent"),
    ],
)
def test_answerable_questions_are_answered_with_correct_citation(
    svc, corpus_dir, question, file, page_key, needle
):
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    lf = next(x for x in manifest["loan_files"] if x["loan_file_id"] == file[:7])
    r = svc.ask(question)
    assert not r.no_answer, r.no_answer_reason
    assert needle in r.answer
    assert r.citations and all(c.citation_verified for c in r.citations)
    top = r.citations[0]
    assert top.filename == file and top.page_number == lf["pages"][page_key]["page"]
    assert r.latency.total_ms >= r.latency.retrieval_ms > 0


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",  # out of scope
        "Who won the 2018 World Cup final?",  # out of scope
        "What is the borrower's monthly HOA fee for LF-1001?",  # missing information
        "What is the flood zone designation for LF-1003?",  # missing information
    ],
)
def test_unanswerable_questions_refuse_without_citations(svc, question):
    r = svc.ask(question)
    assert r.no_answer and r.answer == NO_ANSWER_TEXT and r.citations == []
    assert r.no_answer_reason


def test_low_confidence_skips_llm(indexed_dir):
    class Boom(FakeListChatModel):
        def _call(self, *a, **k):  # pragma: no cover - must not be reached
            raise AssertionError("LLM must not be called below RETRIEVAL_MIN_SCORE")

    s = RAGService(indexed_dir, llm=Boom(responses=["x"]), enable_logging=False)
    r = s.ask("What is the capital of France?")
    assert r.no_answer and "RETRIEVAL_MIN_SCORE" in r.no_answer_reason and r.latency.generation_ms == 0


def test_model_refusal_and_bad_output(indexed_dir):
    q = "What is the prepayment penalty clause for LF-1002?"
    refuse = RAGService(
        indexed_dir,
        llm=FakeListChatModel(
            responses=[json.dumps({"answer": NO_ANSWER_TEXT, "insufficient_evidence": True, "citations": []})]
        ),
        enable_logging=False,
    )
    assert refuse.ask(q).no_answer
    garbage = RAGService(indexed_dir, llm=FakeListChatModel(responses=["???", "!!!"]), enable_logging=False)
    r = garbage.ask(q)
    assert r.no_answer and "unparseable" in r.no_answer_reason


def test_fabricated_citation_is_stripped(indexed_dir):
    fake = json.dumps(
        {
            "answer": "The prepayment penalty is 9% forever.",
            "insufficient_evidence": False,
            "citations": [
                {"chunk_id": "00000000-0000-0000-0000-000000000000:1:0", "supporting_quote": "9% forever"}
            ],
        }
    )
    strict = RAGService(indexed_dir, llm=FakeListChatModel(responses=[fake]), enable_logging=False)
    r = strict.ask("What is the prepayment penalty clause for LF-1002?")
    assert r.no_answer and r.citations == [] and "verified" in r.no_answer_reason
    flag_settings = indexed_dir.model_copy(update={"citation_policy": "flag"})
    flag = RAGService(flag_settings, llm=FakeListChatModel(responses=[fake]), enable_logging=False)
    r2 = flag.ask("What is the prepayment penalty clause for LF-1002?")
    assert r2.no_answer and r2.citations and not r2.citations[0].citation_verified


def test_query_logged_with_redaction_and_feedback(svc):
    r = svc.ask(
        "What is the interest rate in the loan agreement of Rowan Okonkwo for LF-1004? SSN 912-34-5678"
    )
    row = svc.store.get_query(r.query_id)
    payload = row["payload"]
    assert "912-34-5678" not in row["question"] and "[SSN#" in row["question"]
    assert "chunk_texts" not in payload and all("supporting_quote" not in c for c in payload["citations"])
    assert payload["latency_ms"]["total_ms"] > 0 and payload["model"].startswith("extractive")
    assert payload["retrieved"][0]["rank"] == 1 and "reranked" in payload
    svc.feedback(r.query_id, -1, "wrong rate for Rowan Okonkwo")
    fb = svc.store.list_feedback(r.query_id)[0]
    assert fb["rating"] == -1 and "Okonkwo" not in (fb["comment"] or "")
    with pytest.raises(KeyError):
        svc.feedback("nope", 1)
    assert svc.store.list_queries(thumbs_down=True)[0]["query_id"] == r.query_id
    log_file = svc.s.log_dir / "queries.jsonl"
    assert log_file.exists() and "912-34-5678" not in log_file.read_text()
