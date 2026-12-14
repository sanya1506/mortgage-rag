"""``make eval``: ingest the sample corpus fresh, run the golden set, compute metrics, write
eval/report.md + eval/report.json + eval/benchmarks.md, and exit non-zero if any threshold fails."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from mortgage_rag.config import Settings, get_settings
from mortgage_rag.evaluation import metrics as M
from mortgage_rag.evaluation.golden import GoldenItem, load_golden
from mortgage_rag.ingestion.pipeline import IngestionPipeline
from mortgage_rag.service import RAGService

ABLATIONS = {
    "dense_only": dict(use_dense=True, use_sparse=False, rerank=False),
    "sparse_only": dict(use_dense=False, use_sparse=True, rerank=False),
    "hybrid_rrf": dict(use_dense=True, use_sparse=True, rerank=False),
    "hybrid_rrf_rerank": dict(use_dense=True, use_sparse=True, rerank=True),
}


def _dir_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def ingest_benchmark(settings: Settings, corpus: Path, fresh: bool) -> dict[str, Any]:
    if fresh and settings.data_dir.exists():
        shutil.rmtree(settings.data_dir)
    pipe = IngestionPipeline(settings)
    t0 = time.perf_counter()
    reports = pipe.ingest_path(corpus)
    secs = time.perf_counter() - t0
    pages = sum(r.pages for r in reports if not r.skipped)
    del pipe
    return {
        "documents": len(reports),
        "indexed": sum(r.status == "indexed" for r in reports),
        "needs_review": [r.filename for r in reports if r.status == "needs_review"],
        "pages": pages,
        "chunks": sum(r.chunks for r in reports),
        "seconds": round(secs, 2),
        "pages_per_min": round(pages / secs * 60, 1) if secs and pages else None,
    }


def evaluate(settings: Settings, golden: list[GoldenItem], ragas_mode: str = "offline") -> dict[str, Any]:
    svc = RAGService(settings)
    k = settings.final_top_k
    svc.ask("warm up the BM25 index", log=False)
    per_item: list[dict[str, Any]] = []
    latencies: list[float] = []
    ragas_rows: list[dict[str, Any]] = []
    ablation_hits: dict[str, list[float]] = {n: [] for n in ABLATIONS}
    ablation_hit1: dict[str, list[float]] = {n: [] for n in ABLATIONS}
    for item in golden:
        r = svc.ask(item.question, session_id="eval")
        latencies.append(r.latency.total_ms)
        top_ids = [c.chunk_id for c in r.reranked]
        chunks = svc.store.get_chunks(top_ids)
        ctx_pages = [(chunks[c][1].filename, chunks[c][1].page_number) for c in top_ids if c in chunks]
        ctx_texts = [chunks[c][0] for c in top_ids if c in chunks]
        gold = [(g.filename, g.page) for g in item.gold]
        row: dict[str, Any] = {
            "id": item.id,
            "type": item.type,
            "question": item.question,
            "no_answer": r.no_answer,
            "answer": r.answer,
            "confidence": r.confidence,
            "latency_ms": r.latency.total_ms,
            "citations": [
                f"{c.filename} p.{c.page_number}{'' if c.citation_verified else ' (unverified)'}"
                for c in r.citations
            ],
            "gold": [f"{f} p.{p}" for f, p in gold],
        }
        if item.type != "unanswerable":
            row["correct"] = M.answer_correct(r.answer, item.answer_contains) if not r.no_answer else 0.0
            row.update({f"citation_{k_}": v for k_, v in M.citation_scores(r, gold, item.gold_mode).items()})
            row["faithfulness"] = M.faithfulness(r.answer, ctx_texts) if not r.no_answer else 0.0
            row["answer_relevancy"] = (
                M.answer_relevancy(item.question, r.answer, [c.section_title or "" for c in r.citations])
                if not r.no_answer
                else 0.0
            )
            row["context_precision"] = M.context_precision([p in set(gold) for p in ctx_pages])
            row["context_recall"] = M.context_recall(ctx_pages, gold, item.gold_mode)
            ragas_rows.append(
                {
                    "question": item.question,
                    "answer": r.answer,
                    "contexts": ctx_texts,
                    "reference": item.reference_answer,
                }
            )
            for name, flags in ABLATIONS.items():
                rr = svc.retrieve(item.question, **flags)
                pages = [
                    (rr.chunks[c][1].filename, rr.chunks[c][1].page_number) for c in rr.top if c in rr.chunks
                ]
                ablation_hits[name].append(M.hit_at_k(pages, gold, k))
                ablation_hit1[name].append(M.hit_at_k(pages, gold, 1))
        per_item.append(row)

    ans = [x for x in per_item if x["type"] != "unanswerable"]

    def col(name: str, rows: list[dict[str, Any]] = ans) -> list[float]:
        return [x[name] for x in rows if x.get(name) is not None]

    if ragas_mode == "ragas":  # pragma: no cover - needs keys
        from mortgage_rag.evaluation.ragas_adapter import run_ragas

        ragas = run_ragas(ragas_rows)
    else:
        ragas = {
            m: M.mean(col(m))
            for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
        }
    na = M.no_answer_pr([x["no_answer"] for x in per_item], [x["type"] == "unanswerable" for x in per_item])
    summary = {
        "answer_accuracy": M.mean(col("correct")),
        "answered_rate": M.mean([0.0 if x["no_answer"] else 1.0 for x in ans]),
        "ragas_mode": ragas_mode,
        "ragas": ragas,
        "citation": {
            "citation_precision": M.mean(col("citation_precision")),
            "citation_recall": M.mean(col("citation_recall")),
            "page_accuracy": M.mean(col("citation_page_accuracy")),
            "citations_returned": sum(len(x["citations"]) for x in ans),
        },
        "no_answer": na,
        "retrieval": {
            name: {f"hit@{k}": M.mean(v), "hit@1": M.mean(ablation_hit1[name])}
            for name, v in ablation_hits.items()
        },
        "latency_ms": {
            "p50": M.percentile(latencies, 50),
            "p95": M.percentile(latencies, 95),
            "mean": M.mean(latencies),
        },
        "by_type": {
            t: {
                "n": sum(x["type"] == t for x in per_item),
                "accuracy": M.mean(col("correct", [x for x in ans if x["type"] == t])),
            }
            for t in ("answerable", "multi_doc", "unanswerable")
        },
    }
    return {"summary": summary, "items": per_item}


def _get(d: dict[str, Any], dotted: str) -> Any:
    for part in dotted.split("."):
        d = d.get(part) if isinstance(d, dict) else None  # type: ignore[assignment]
    return d


def check_thresholds(summary: dict[str, Any], thresholds: dict[str, Any]) -> list[str]:
    failures = []
    for key, floor in (thresholds.get("min") or {}).items():
        v = _get(summary, key)
        if v is None or v < floor:
            failures.append(f"{key} = {v} < {floor}")
    for key, ceil in (thresholds.get("max") or {}).items():
        v = _get(summary, key)
        if v is None or v > ceil:
            failures.append(f"{key} = {v} > {ceil}")
    return failures


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3f}"
    return "n/a" if v is None else str(v)


def write_reports(
    out: Path,
    result: dict[str, Any],
    ingest: dict[str, Any],
    index: dict[str, Any],
    settings: Settings,
    profile: str,
    failures: list[str],
    k: int,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    s = result["summary"]
    meta = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile": profile,
        "llm": f"{settings.llm_provider}:{settings.resolved_llm_model}",
        "embeddings": settings.resolved_embedding_model,
        "reranker": settings.reranker,
        "vector_db": settings.vector_db,
        "retrieval_min_score": settings.resolved_min_score,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    (out / "report.json").write_text(
        json.dumps(
            {"meta": meta, "ingestion": ingest, "index": index, **result, "threshold_failures": failures},
            indent=2,
        ),
        encoding="utf-8",
    )
    r = s["ragas"]
    lines = [
        "# Evaluation report",
        "",
        f"Generated {meta['generated_at']} - profile `{profile}` - LLM `{meta['llm']}` - embeddings "
        f"`{meta['embeddings']}` - reranker `{meta['reranker']}` - {len(result['items'])} golden questions.",
        "",
        f"**Threshold gate: {'PASS' if not failures else 'FAIL'}**"
        + ("" if not failures else "\n\n" + "\n".join(f"- {f}" for f in failures)),
        "",
        "## Answer quality",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer accuracy (gold facts present) | {_fmt(s['answer_accuracy'])} |",
        f"| Answered rate (answerable questions) | {_fmt(s['answered_rate'])} |",
        "",
        f"## RAGAS metrics (mode: `{s['ragas_mode']}`)",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[
            f"| {m} | {_fmt(r.get(m))} |"
            for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
        ],
        "",
        "> `offline` mode re-implements the four RAGAS metrics with deterministic lexical judgements so CI can run "
        "without API keys. Run with `EVAL_RAGAS_MODE=ragas` and a real LLM for the library implementation.",
        "",
        "## Citation accuracy (tracked separately from RAGAS)",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {m} | {_fmt(v)} |" for m, v in s["citation"].items()],
        "",
        "## No-answer handling",
        "",
        "| Metric | Value |",
        "|---|---|",
        *[f"| {m} | {_fmt(v)} |" for m, v in s["no_answer"].items()],
        "",
        f"## Retrieval ablation (hit-rate, k={k})",
        "",
        f"| Configuration | hit@{k} | hit@1 |",
        "|---|---|---|",
        *[f"| {n} | {_fmt(v[f'hit@{k}'])} | {_fmt(v['hit@1'])} |" for n, v in s["retrieval"].items()],
        "",
        "## By question type",
        "",
        "| Type | n | accuracy |",
        "|---|---|---|",
        *[f"| {t} | {v['n']} | {_fmt(v['accuracy'])} |" for t, v in s["by_type"].items()],
        "",
        "## Per-question results",
        "",
        "| id | type | refused | correct | citations | gold |",
        "|---|---|---|---|---|---|",
        *[
            f"| {x['id']} | {x['type']} | {x['no_answer']} | {_fmt(x.get('correct'))} | {'; '.join(x['citations']) or '-'} | "
            f"{'; '.join(x['gold']) or '-'} |"
            for x in result["items"]
        ],
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lat = s["latency_ms"]
    bench = [
        "# Performance benchmarks",
        "",
        f"Generated {meta['generated_at']} on `{meta['platform']}` (Python {meta['python']}), profile `{profile}`.",
        "",
        "## Ingestion",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Documents | {ingest['documents']} ({ingest['indexed']} indexed, {len(ingest['needs_review'])} sent to review) |",
        f"| Pages | {ingest['pages']} |",
        f"| Chunks | {ingest['chunks']} |",
        f"| Wall time | {ingest['seconds']} s |",
        f"| **Throughput** | **{_fmt(ingest['pages_per_min'])} pages/min** |",
        "",
        "## Query latency (end-to-end `ask`, golden set)",
        "",
        "| Metric | ms |",
        "|---|---|",
        f"| p50 | {_fmt(lat['p50'])} |",
        f"| p95 | {_fmt(lat['p95'])} |",
        f"| mean | {_fmt(lat['mean'])} |",
        "",
        "## Index size",
        "",
        "| Component | Size |",
        "|---|---|",
        *[f"| {k_} | {v / 1024 / 1024:.2f} MiB |" for k_, v in index.items()],
        "",
        "Notes: the offline profile uses hash embeddings, the lexical reranker and the extractive model, so latency "
        "excludes network/LLM time. With GPT-4 Turbo + Cohere Rerank expect generation to dominate (seconds). "
        "Ingestion time is dominated by pdfplumber table extraction on amortization-schedule pages.",
    ]
    (out / "benchmarks.md").write_text("\n".join(bench) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Run the evaluation suite")
    ap.add_argument("--golden", default="eval/golden.jsonl")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default="eval")
    ap.add_argument("--thresholds", default="eval/thresholds.yaml")
    ap.add_argument("--no-fresh", action="store_true", help="reuse the existing index")
    a = ap.parse_args(argv)
    settings = get_settings()
    profile = os.environ.get("EVAL_PROFILE") or (
        "offline" if settings.llm_provider == "extractive" else "production"
    )
    ragas_mode = os.environ.get("EVAL_RAGAS_MODE", "offline")
    ingest = ingest_benchmark(settings, Path(a.corpus), fresh=not a.no_fresh)
    golden = load_golden(Path(a.golden))
    result = evaluate(settings, golden, ragas_mode)
    index = {
        "ChromaDB (vectors)": _dir_size(settings.chroma_path),
        "SQLite (chunks, docs, logs)": _dir_size(settings.db_path),
    }
    thresholds = (
        (yaml.safe_load(Path(a.thresholds).read_text()) or {}).get(profile, {})
        if Path(a.thresholds).exists()
        else {}
    )
    failures = check_thresholds(result["summary"], thresholds)
    write_reports(Path(a.out), result, ingest, index, settings, profile, failures, settings.final_top_k)
    print(json.dumps(result["summary"], indent=2))
    if failures:
        print("THRESHOLD FAILURES:\n" + "\n".join(failures), file=sys.stderr)
        return 1
    print("all thresholds passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
