"""Evaluation metrics: citation accuracy, no-answer P/R, retrieval hit-rate, and offline RAGAS-style metrics.

The four RAGAS metrics are computed by the ``ragas`` library when ``EVAL_RAGAS_MODE=ragas`` (requires an LLM
key). Otherwise the offline functions below approximate them with deterministic lexical judgements and are
labelled "offline" in the report - useful as a regression gate, not as an absolute quality number.
"""

from __future__ import annotations

import statistics

from mortgage_rag.generation.citations import lexical_entailment
from mortgage_rag.retrieval.text import query_terms, split_sentences, terms
from mortgage_rag.schemas.answers import AnswerResult

Page = tuple[str, int]


def safe_div(a: float, b: float) -> float | None:
    return a / b if b else None


def mean(xs: list[float]) -> float | None:
    return round(statistics.fmean(xs), 4) if xs else None


def percentile(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


# ------------------------------------------------------------------ citations (D)
def citation_scores(result: AnswerResult, gold: list[Page], gold_mode: str) -> dict[str, float | None]:
    cites = [(c.filename, c.page_number) for c in result.citations]
    if not cites:
        return {"precision": None, "recall": 0.0 if gold else None, "page_accuracy": 0.0 if gold else None}
    gold_set = set(gold)
    correct = [c for c in result.citations if c.citation_verified and (c.filename, c.page_number) in gold_set]
    precision = len(correct) / len(cites)
    covered = {p for p in cites if p in gold_set}
    recall = (len(covered) / len(gold_set)) if gold_mode == "all" else (1.0 if covered else 0.0)
    gold_files = {f for f, _ in gold}
    first_in_gold_file = next((p for p in cites if p[0] in gold_files), cites[0])
    page_accuracy = 1.0 if first_in_gold_file in gold_set else 0.0
    return {"precision": precision, "recall": recall, "page_accuracy": page_accuracy}


# ------------------------------------------------------------------ retrieval
def hit_at_k(retrieved_pages: list[Page], gold: list[Page], k: int) -> float:
    return 1.0 if set(retrieved_pages[:k]) & set(gold) else 0.0


# ------------------------------------------------------------------ offline RAGAS-style metrics
def faithfulness(answer: str, contexts: list[str]) -> float | None:
    """Share of answer sentences supported by the retrieved contexts."""
    sents = [s for s in split_sentences(answer) if terms(s)]
    if not sents:
        return None
    ctx = "\n".join(contexts)
    return sum(1 for s in sents if lexical_entailment(s, ctx)) / len(sents)


def answer_relevancy(question: str, answer: str, cited_sections: list[str]) -> float | None:
    """Share of the question's content terms addressed by the answer (or the cited section headings)."""
    q = query_terms(question)
    if not q:
        return None
    a = set(terms(answer + " " + " ".join(cited_sections)))
    return sum(1 for t in q if t in a) / len(q)


def context_precision(relevance: list[bool]) -> float | None:
    """Average precision of relevant contexts over the ranked list (RAGAS definition with binary relevance)."""
    if not any(relevance):
        return 0.0 if relevance else None
    hits, total = 0, 0.0
    for i, rel in enumerate(relevance, start=1):
        if rel:
            hits += 1
            total += hits / i
    return total / hits


def context_recall(context_pages: list[Page], gold: list[Page], gold_mode: str) -> float | None:
    if not gold:
        return None
    found = set(context_pages) & set(gold)
    return len(found) / len(set(gold)) if gold_mode == "all" else (1.0 if found else 0.0)


def answer_correct(answer: str, must_contain: list[str]) -> float | None:
    if not must_contain:
        return None
    low = " ".join(answer.split()).lower()
    return 1.0 if all(" ".join(m.split()).lower() in low for m in must_contain) else 0.0


def no_answer_pr(pred_refused: list[bool], truly_unanswerable: list[bool]) -> dict[str, float | None]:
    tp = sum(p and t for p, t in zip(pred_refused, truly_unanswerable, strict=True))
    fp = sum(p and not t for p, t in zip(pred_refused, truly_unanswerable, strict=True))
    fn = sum((not p) and t for p, t in zip(pred_refused, truly_unanswerable, strict=True))
    precision, recall = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    f1 = (
        safe_div(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
