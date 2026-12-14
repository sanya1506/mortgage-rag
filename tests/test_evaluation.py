import json

import pytest

from mortgage_rag.evaluation import metrics as M
from mortgage_rag.evaluation.golden import build_golden, load_golden, write_golden
from mortgage_rag.evaluation.runner import check_thresholds, evaluate, write_reports
from mortgage_rag.schemas.answers import AnswerResult, VerifiedCitation


def _cite(f, p, ok=True):
    return VerifiedCitation(
        chunk_id="c",
        document_id="d",
        filename=f,
        page_number=p,
        supporting_quote="q",
        citation_verified=ok,
        retrieved=True,
        quote_match_score=100,
    )


def test_citation_scores():
    r = AnswerResult(
        query_id="q", question="x", answer="a", citations=[_cite("a.pdf", 2), _cite("b.pdf", 1, False)]
    )
    s = M.citation_scores(r, [("a.pdf", 2), ("c.pdf", 1)], "all")
    assert s == {"precision": 0.5, "recall": 0.5, "page_accuracy": 1.0}
    assert M.citation_scores(r, [("a.pdf", 3)], "any")["page_accuracy"] == 0.0
    empty = AnswerResult(query_id="q", question="x", answer="a")
    assert M.citation_scores(empty, [("a.pdf", 1)], "any") == {
        "precision": None,
        "recall": 0.0,
        "page_accuracy": 0.0,
    }


def test_metric_helpers():
    assert M.context_precision([False, True, True]) == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert M.context_precision([False]) == 0.0 and M.context_precision([]) is None
    assert M.context_recall([("a", 1)], [("a", 1), ("b", 2)], "all") == 0.5
    assert (
        M.context_recall([("a", 1)], [("a", 1), ("b", 2)], "any") == 1.0
        and M.context_recall([], [], "any") is None
    )
    assert M.hit_at_k([("a", 1), ("b", 2)], [("b", 2)], 1) == 0.0
    assert M.answer_correct("Rate is 6.250%.", ["6.250%"]) == 1.0 and M.answer_correct("x", []) is None
    assert (
        M.faithfulness("Borrower owes a balloon payment.", ["Borrower will owe a balloon payment of $5."])
        == 1.0
    )
    assert M.faithfulness("", ["x"]) is None
    assert M.answer_relevancy("What is the interest rate?", "The interest rate is 6%.", []) == 1.0
    assert M.answer_relevancy("what is it", "x", []) is None
    pr = M.no_answer_pr([True, True, False], [True, False, True])
    assert pr["precision"] == 0.5 and pr["recall"] == 0.5 and pr["f1"] == 0.5
    assert M.percentile([1, 2, 3, 4], 50) == 2.5 and M.percentile([], 50) is None and M.mean([]) is None


def test_golden_set(corpus_dir, tmp_path):
    manifest = json.loads((corpus_dir / "manifest.json").read_text())
    items = build_golden(manifest)
    assert len(items) >= 30
    kinds = {i.type for i in items}
    assert kinds == {"answerable", "multi_doc", "unanswerable"}
    assert all(i.gold for i in items if i.type != "unanswerable")
    assert all(len(i.gold) >= 2 for i in items if i.type == "multi_doc")
    write_golden(items, tmp_path / "g.jsonl")
    assert load_golden(tmp_path / "g.jsonl") == items


def test_thresholds():
    s = {"a": 0.9, "b": {"c": 100.0}}
    assert check_thresholds(s, {"min": {"a": 0.8}, "max": {"b.c": 200}}) == []
    fails = check_thresholds(s, {"min": {"a": 0.95, "missing": 1}, "max": {"b.c": 50}})
    assert len(fails) == 3


def test_evaluate_end_to_end(indexed_dir, corpus_dir, tmp_path):
    items = build_golden(json.loads((corpus_dir / "manifest.json").read_text()))
    subset = (
        [i for i in items if i.type == "answerable"][:3]
        + [i for i in items if i.type != "answerable"][:2]
        + [i for i in items if i.type == "unanswerable"][:2]
    )
    res = evaluate(indexed_dir, subset)
    s = res["summary"]
    assert s["answer_accuracy"] >= 0.6 and s["no_answer"]["recall"] == 1.0
    assert set(s["retrieval"]) == {"dense_only", "sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"}
    assert s["latency_ms"]["p95"] >= s["latency_ms"]["p50"] > 0
    ingest = {
        "documents": 1,
        "indexed": 1,
        "needs_review": [],
        "pages": 2,
        "chunks": 3,
        "seconds": 1.0,
        "pages_per_min": 120.0,
    }
    write_reports(tmp_path, res, ingest, {"x": 1024}, indexed_dir, "offline", [], 5)
    assert "Citation accuracy" in (tmp_path / "report.md").read_text()
    assert "pages/min" in (tmp_path / "benchmarks.md").read_text()
    assert json.loads((tmp_path / "report.json").read_text())["meta"]["profile"] == "offline"
