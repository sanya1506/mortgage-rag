"""Command-line interface: python -m mortgage_rag.cli <command> ..."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from mortgage_rag.config import get_settings


def _svc():
    from mortgage_rag.service import RAGService

    return RAGService(get_settings())


def cmd_generate_corpus(a: argparse.Namespace) -> None:
    from mortgage_rag.synthetic.corpus import generate_corpus

    facts = generate_corpus(Path(a.out), a.files, a.seed)
    print(f"generated {len(facts)} loan files in {a.out}")


def cmd_ingest(a: argparse.Namespace) -> None:
    from mortgage_rag.ingestion.pipeline import IngestionPipeline

    reports = IngestionPipeline(get_settings()).ingest_path(Path(a.path), a.loan_file_id, force=a.reindex)
    counts: dict[str, int] = {}
    for r in reports:
        counts[r.status] = counts.get(r.status, 0) + 1
        if r.status != "indexed":
            print(f"{r.status:13s} {r.filename}: {'; '.join(r.reasons)}")
    print(
        json.dumps(
            {
                "documents": len(reports),
                "by_status": counts,
                "pages": sum(r.pages for r in reports),
                "chunks": sum(r.chunks for r in reports),
                "skipped_unchanged": sum(r.skipped for r in reports),
            }
        )
    )


def cmd_ask(a: argparse.Namespace) -> None:
    from mortgage_rag.vectorstore.base import SearchFilter

    flt = SearchFilter(loan_file_ids=tuple(a.loan_file or ()))
    r = _svc().ask(a.question, flt=None if flt.is_empty() else flt, session_id="cli")
    if a.json:
        print(r.model_dump_json(indent=2))
        return
    print(r.answer)
    if r.no_answer and r.scope_note:
        print(f"  ({r.scope_note})")
    for i, c in enumerate(r.citations, 1):
        print(
            f"  [{i}] {c.filename} p.{c.page_number} {c.section_title or ''} verified={c.citation_verified}"
        )
    print(f"(confidence {r.confidence:.2f}, {r.latency.total_ms:.0f} ms, query_id {r.query_id})")


def cmd_review(a: argparse.Namespace) -> None:
    from mortgage_rag.ingestion.pipeline import IngestionPipeline

    pipe = IngestionPipeline(get_settings())
    if a.action == "list":
        for item in pipe.store.list_review_queue():
            print(
                f"#{item['id']} {item['loan_file_id']} {item['filename']} conf={item['ocr_doc_confidence']}: "
                + "; ".join(item["reasons"])
            )
    elif a.action == "approve":
        print(asdict(pipe.approve_review(a.id, a.reviewer)))
    else:
        pipe.reject_review(a.id, a.reviewer)
        print(f"rejected review item {a.id}")


def cmd_usecase(a: argparse.Namespace) -> None:
    svc = _svc()
    out = Path(a.out) if a.out else None
    if a.name == "respa":
        from mortgage_rag.usecases.respa_summary import summarize_respa

        text = summarize_respa(svc, a.loan_file or None).to_markdown()
    elif a.name == "compare":
        from mortgage_rag.usecases.compare import compare_appraisal_vs_sale

        text = "\n\n".join(
            compare_appraisal_vs_sale(svc, lf).to_markdown()
            for lf in (a.loan_file or svc.store.list_loan_files())
        )
    elif a.name == "balloon":
        from mortgage_rag.usecases.balloon import flag_balloon_loans, rows_to_csv, rows_to_markdown

        rows = flag_balloon_loans(svc, a.loan_file or None)
        text = rows_to_csv(rows) if (out and out.suffix == ".csv") else rows_to_markdown(rows)
    elif a.name == "classify":
        from mortgage_rag.usecases.classify import classify_portfolio

        lines = ["| Loan file | Mortgage type | Status | Risk tier | Risk reasons |", "|---|---|---|---|---|"]
        for c in classify_portfolio(svc, a.loan_file or None):
            lines.append(
                f"| {c.loan_file_id} | {c.mortgage_type.label} | {c.loan_status.label} | {c.risk_tier.label} | "
                f"{'; '.join(c.risk_tier.reasons)} |"
            )
        text = "\n".join(lines)
    else:
        from mortgage_rag.usecases.summary_sheet import build_summary_sheet

        if not a.loan_file:
            sys.exit("sheet requires --loan-file")
        sheet = build_summary_sheet(svc, a.loan_file[0])
        if out and out.suffix == ".pdf":
            sheet.to_pdf(out)
            print(f"wrote {out}")
            return
        text = sheet.to_markdown()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(text)


def cmd_purge_logs(a: argparse.Namespace) -> None:
    from mortgage_rag.store import Store

    s = get_settings()
    print(f"purged {Store(s.db_path).purge_older_than(a.days or s.log_retention_days)} queries")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="mortgage-rag")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate-corpus")
    g.add_argument("--out", default="data/corpus")
    g.add_argument("--files", type=int, default=12)
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(fn=cmd_generate_corpus)
    i = sub.add_parser("ingest")
    i.add_argument("path")
    i.add_argument("--loan-file-id")
    i.add_argument("--reindex", action="store_true")
    i.set_defaults(fn=cmd_ingest)
    q = sub.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--loan-file", action="append")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_ask)
    r = sub.add_parser("review")
    r.add_argument("action", choices=["list", "approve", "reject"])
    r.add_argument("--id", type=int)
    r.add_argument("--reviewer", default="cli")
    r.set_defaults(fn=cmd_review)
    u = sub.add_parser("usecase")
    u.add_argument("name", choices=["respa", "compare", "balloon", "classify", "sheet"])
    u.add_argument("--loan-file", action="append")
    u.add_argument("--out")
    u.set_defaults(fn=cmd_usecase)
    pl = sub.add_parser("purge-logs")
    pl.add_argument("--days", type=int)
    pl.set_defaults(fn=cmd_purge_logs)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
