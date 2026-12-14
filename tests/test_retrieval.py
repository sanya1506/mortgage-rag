import types

import pytest

from mortgage_rag.retrieval.bm25 import BM25Index
from mortgage_rag.retrieval.hybrid import reciprocal_rank_fusion
from mortgage_rag.retrieval.rerank import (
    CohereReranker,
    CrossEncoderReranker,
    LexicalReranker,
    PassthroughReranker,
    get_reranker,
)
from mortgage_rag.retrieval.text import query_terms, split_sentences, stem, terms
from mortgage_rag.service import RAGService, scope_from_question
from mortgage_rag.store import Store
from mortgage_rag.vectorstore.base import SearchFilter


def test_text_utils():
    assert stem("servicer") == stem("servicing") == "servic"
    assert stem("properties") == "property" and stem("1,000") == "1,000" and stem("loan") == "loan"
    assert terms("The Payments are due") == ["payment", "due"]
    assert query_terms("What is the prepayment penalty clause for LF-1002?") == ["prepayment", "penalty"]
    assert split_sentences("11. TITLE\n\nIt is 3%. Next one here.\n| a | b |") == [
        "11. TITLE",
        "It is 3%.",
        "Next one here.",
        "| a | b |",
    ]


def test_rrf():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60)
    assert [c for c, _ in fused] == ["a", "c", "b"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_bm25_search_filter_and_idf(indexed_dir):
    bm = BM25Index(Store(indexed_dir.db_path))
    hits = bm.search("balloon payment", 5, SearchFilter(loan_file_ids=("LF-1006",)))
    assert hits
    assert bm.idf("zzzunseen") > bm.idf("borrow") and not bm.known("zzzunseen") and bm.known("borrow")
    assert bm.search("the of and", 5) == [] and bm.size > 100


def test_rerankers():
    lex = LexicalReranker()
    docs = [("a", "Borrower will owe a balloon payment of $100."), ("b", "Escrow items are due monthly.")]
    ranked = lex.rerank("balloon payment amount", docs, 2)
    assert ranked[0][0] == "a" and 0 < ranked[0][1] <= 1 and ranked[1][1] == 0
    assert lex.score("the of", "x") == 0.0
    unknown = LexicalReranker(known=lambda t: t != "hoa")
    assert unknown.score("hoa payment", "payment due") < LexicalReranker().score("hoa payment", "payment due")
    fake = types.SimpleNamespace(
        rerank=lambda **kw: types.SimpleNamespace(
            results=[
                types.SimpleNamespace(index=1, relevance_score=0.9),
                types.SimpleNamespace(index=0, relevance_score=0.2),
            ]
        )
    )
    assert CohereReranker("m", client=fake).rerank("q", docs, 2) == [("b", 0.9), ("a", 0.2)]
    assert CohereReranker("m", client=fake).rerank("q", [], 2) == []
    ce = CrossEncoderReranker("m", encoder=types.SimpleNamespace(predict=lambda pairs: [-2.0, 3.0]))
    out = ce.rerank("q", docs, 1)
    assert out[0][0] == "b" and out[0][1] > 0.9 and ce.rerank("q", [], 1) == []
    assert PassthroughReranker().rerank("q", docs, 5) == [("a", 1.0), ("b", 0.5)]


def test_get_reranker(settings):
    assert get_reranker(settings).name == "lexical"
    assert get_reranker(settings.model_copy(update={"reranker": "none"})).name == "none"


def test_scope_from_question():
    assert scope_from_question("compare lf-1002 and LF-1003") == SearchFilter(
        loan_file_ids=("LF-1002", "LF-1003")
    )
    assert scope_from_question("all loans") is None


def test_hybrid_ablation_modes(indexed_dir):
    svc = RAGService(indexed_dir, enable_logging=False)
    q = "prepayment penalty LF-1005"
    for dense, sparse in [(True, False), (False, True), (True, True)]:
        rr = svc.retrieve(q, use_dense=dense, use_sparse=sparse)
        assert rr.top, (dense, sparse)
        metas = [rr.chunks[c][1] for c in rr.top]
        assert all(m.loan_file_id == "LF-1005" for m in metas)
    no_rerank = svc.retrieve(q, rerank=False)
    assert no_rerank.confidence == 1.0 and len(no_rerank.top) == indexed_dir.final_top_k
