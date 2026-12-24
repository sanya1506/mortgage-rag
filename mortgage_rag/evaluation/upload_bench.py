"""Upload benchmark: generate varied documents with known facts, ingest each one the way the app does
(as its own loan file), ask every question scoped to it, and grade each answer against the truth.

    python -m mortgage_rag.evaluation.upload_bench --seed 101 --docs 24 --out eval/upload_bench

Outcomes per question:
  answerable:   correct | wrong (answered, true value absent) | refused
  unanswerable: refused_ok | false_answer
A "correct" answer must contain the true value (numbers compared numerically, dates in any common
format, names/phrases case-insensitively) and cite the uploaded document.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from mortgage_rag.config import Settings, get_settings
from mortgage_rag.ingestion.pipeline import IngestionPipeline
from mortgage_rag.service import RAGService
from mortgage_rag.synthetic.varied import BenchDoc, Fact, generate
from mortgage_rag.vectorstore.base import SearchFilter

NUM_RE = re.compile(r"(?<![\w.\-/])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.\-/])\d+(?:\.\d+)?(?![\-/]\d)")
MONTHS = [
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
]
DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), lambda m: date(int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), lambda m: date(int(m[3]), int(m[1]), int(m[2]))),
    (
        re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.I),
        lambda m: date(int(m[3]), MONTHS.index(m[1].lower()) + 1, int(m[2])),
    ),
    (
        re.compile(r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", re.I),
        lambda m: date(int(m[3]), MONTHS.index(m[2].lower()) + 1, int(m[1])),
    ),
]


def numbers_in(text: str) -> list[float]:
    """Numbers in text, ignoring those that are part of a date (2026-10-01, 10/01/2026, 1 October 2026)."""
    for rx, _ in DATE_PATTERNS:
        text = rx.sub(" ", text)
    return [float(n.replace(",", "")) for n in NUM_RE.findall(text)]


def dates_in(text: str) -> set[date]:
    out = set()
    for rx, conv in DATE_PATTERNS:
        for m in rx.finditer(text):
            try:
                out.add(conv(m))
            except ValueError:
                continue
    return out


def contains_fact(text: str, fact: Fact) -> bool:
    if fact.kind in ("money", "percent", "number"):
        targets = [float(fact.value), *fact.alts]
        return any(abs(n - t) < 0.005 for n in numbers_in(text) for t in targets)
    if fact.kind == "date":
        return date.fromisoformat(fact.value) in dates_in(text)
    low = text.lower()
    return any(a.lower() in low for a in fact.accept)


@dataclass
class Graded:
    doc_id: str
    style: str
    fmt: str
    fact: str | None
    question: str
    outcome: str
    answer: str
    confidence: float
    cited: str
    reason: str | None
    in_text: bool | None = None  # true value present in the extracted (OCR'd / converted) text


def grade(doc: BenchDoc, q: dict, ans, text: str = "") -> Graded:
    fact = doc.facts.get(q["fact"]) if q["fact"] else None
    cited_ok = all(c.filename == doc.filename for c in ans.citations) and bool(ans.citations)
    if fact is None:
        outcome = "refused_ok" if ans.no_answer else "false_answer"
    elif ans.no_answer:
        outcome = "refused"
    else:
        outcome = "correct" if contains_fact(ans.answer, fact) and cited_ok else "wrong"
    return Graded(
        doc.doc_id,
        doc.style,
        doc.fmt,
        q["fact"],
        q["question"],
        outcome,
        ans.answer,
        ans.confidence,
        "; ".join(f"{c.filename} p.{c.page_number}" for c in ans.citations),
        ans.no_answer_reason,
        contains_fact(text, fact) if fact is not None and text else None,
    )


def _base_settings(work: Path, base_index: Path | None, calibrate: bool = False) -> Settings:
    upd: dict = {"data_dir": work / "index", "log_dir": work / "logs"}
    if calibrate:  # answer everything; the threshold is then chosen offline from the recorded confidences
        upd |= {"retrieval_min_score": 0.0, "retrieval_min_score_scoped": 0.0}
    s = get_settings().model_copy(update=upd)
    if base_index and (base_index / "rag.db").exists():
        shutil.copytree(base_index, s.data_dir)  # the sample corpus stays as realistic background
    return s


def run(
    seed: int,
    n_docs: int,
    base_index: Path | None = None,
    keep: Path | None = None,
    holdout: bool = False,
    calibrate: bool = False,
) -> dict:
    work = Path(tempfile.mkdtemp(prefix="upload_bench_"))
    try:
        docs = generate(keep or work / "docs", n_docs, seed, holdout=holdout)
        src = keep or work / "docs"
        s = _base_settings(work, base_index, calibrate)
        svc = RAGService(s)
        pipe = IngestionPipeline(s, store=svc.store, vectors=svc.vectors, embeddings=svc.embeddings)
        ingest: dict[str, dict] = {}
        texts: dict[str, str] = {}
        t0 = time.perf_counter()
        for d in docs:
            rep = pipe.ingest_file(src / d.filename, d.loan_file_id)
            text = "\n".join(t for _, t, m in svc.store.iter_chunks() if m.loan_file_id == d.loan_file_id)
            texts[d.doc_id] = text
            found = [k for k, f in d.facts.items() if contains_fact(text, f)]
            ingest[d.doc_id] = {
                "file": d.filename,
                "status": rep.status,
                "pages": rep.pages,
                "chunks": rep.chunks,
                "reasons": rep.reasons,
                "facts_in_text": f"{len(found)}/{len(d.facts)}",
                "facts_missing": sorted(set(d.facts) - set(found)),
            }
        ingest_s = time.perf_counter() - t0
        rows: list[Graded] = []
        t1 = time.perf_counter()
        for d in docs:
            flt = SearchFilter(loan_file_ids=(d.loan_file_id,))
            for q in d.questions:
                rows.append(grade(d, q, svc.ask(q["question"], flt=flt, log=False), texts[d.doc_id]))
        ask_s = time.perf_counter() - t1
        return summarize(rows, docs, ingest, seed, ingest_s, ask_s, svc.model_name)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _rate(c: Counter, good: str, total_keys: tuple[str, ...]) -> float | None:
    n = sum(c[k] for k in total_keys)
    return round(c[good] / n, 4) if n else None


def summarize(rows, docs, ingest, seed, ingest_s, ask_s, model) -> dict:
    ans_keys, un_keys = ("correct", "wrong", "refused"), ("refused_ok", "false_answer")
    overall = Counter(r.outcome for r in rows)

    def table(key) -> dict:
        groups: dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            groups[key(r)][r.outcome] += 1
        return {
            g: {
                "accuracy": _rate(c, "correct", ans_keys),
                "wrong": _rate(c, "wrong", ans_keys),
                "refused": _rate(c, "refused", ans_keys),
                "n": sum(c[k] for k in ans_keys),
            }
            for g, c in sorted(groups.items())
        }

    answerable = [r for r in rows if r.fact]
    return {
        "meta": {
            "seed": seed,
            "docs": len(docs),
            "questions": len(rows),
            "model": model,
            "generated": datetime.now().isoformat(timespec="seconds"),
            "ingest_seconds": round(ingest_s, 1),
            "ask_ms_mean": round(1000 * ask_s / max(len(rows), 1), 1),
        },
        "summary": {
            "answer_accuracy": _rate(overall, "correct", ans_keys),
            "wrong_answer_rate": _rate(overall, "wrong", ans_keys),
            "refusal_rate_answerable": _rate(overall, "refused", ans_keys),
            "refusal_correct_unanswerable": _rate(overall, "refused_ok", un_keys),
            "facts_in_extracted_text": round(
                sum(bool(r.in_text) for r in answerable) / max(len(answerable), 1), 4
            ),
            "accuracy_when_fact_in_text": round(
                sum(r.outcome == "correct" for r in answerable if r.in_text)
                / max(sum(bool(r.in_text) for r in answerable), 1),
                4,
            ),
            "answerable": len(answerable),
            "unanswerable": len(rows) - len(answerable),
            "counts": dict(overall),
        },
        "ingest": ingest,
        "by_fact": table(lambda r: r.fact or "(not in document)"),
        "by_style": table(lambda r: r.style),
        "by_format": table(lambda r: r.fmt),
        "rows": [r.__dict__ for r in rows],
    }


def sweep(rows: list[dict], thresholds: list[float] | None = None) -> list[dict]:
    """What each scoped threshold would give, from a --calibrate run (gate off, confidences recorded)."""
    out = []
    for t in thresholds or [round(0.05 * i, 2) for i in range(0, 15)]:
        c: Counter = Counter()
        for r in rows:
            gated = r["confidence"] < t
            if r["fact"] is None:
                c["refused_ok" if gated or r["outcome"] == "refused_ok" else "false_answer"] += 1
            else:
                c["refused" if gated else r["outcome"]] += 1
        n_a = c["correct"] + c["wrong"] + c["refused"]
        n_u = c["refused_ok"] + c["false_answer"]
        out.append(
            {
                "threshold": t,
                "accuracy": round(c["correct"] / n_a, 4),
                "wrong": round(c["wrong"] / n_a, 4),
                "refused": round(c["refused"] / n_a, 4),
                "correct_refusal": round(c["refused_ok"] / n_u, 4) if n_u else None,
            }
        )
    return out


def recommend(table: list[dict], min_refusal: float = 0.97, max_extra_wrong: float = 0.02) -> dict:
    """Highest-accuracy threshold that keeps correct refusals >= min_refusal and wrong answers within
    max_extra_wrong of the strictest threshold tried."""
    base_wrong = min(r["wrong"] for r in table)
    ok = [
        r
        for r in table
        if (r["correct_refusal"] or 0) >= min_refusal and r["wrong"] <= base_wrong + max_extra_wrong
    ]
    return max(ok, key=lambda r: (r["accuracy"], r["threshold"])) if ok else table[-1]


def to_markdown(rep: dict, max_failures: int = 40) -> str:
    m, s = rep["meta"], rep["summary"]
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    out = [
        f"# Upload benchmark (seed {m['seed']})",
        "",
        f"{m['docs']} generated documents, {m['questions']} questions, model `{m['model']}`, generated "
        f"{m['generated']}. Each document is ingested as its own loan file and every question is asked "
        "scoped to it, as the app does after an upload.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer accuracy (answerable) | **{pct(s['answer_accuracy'])}** |",
        f"| Wrong answers (answerable) | {pct(s['wrong_answer_rate'])} |",
        f"| Refused although answerable | {pct(s['refusal_rate_answerable'])} |",
        f"| Correct refusals (fact not in document) | {pct(s['refusal_correct_unanswerable'])} |",
        f"| Facts readable in extracted text (conversion/OCR) | {pct(s['facts_in_extracted_text'])} |",
        f"| Answer accuracy where the fact was readable | {pct(s['accuracy_when_fact_in_text'])} |",
        f"| Questions (answerable / not in document) | {s['answerable']} / {s['unanswerable']} |",
        f"| Mean time per question | {m['ask_ms_mean']} ms |",
        "",
    ]
    for title, key in (("By format", "by_format"), ("By writing style", "by_style"), ("By fact", "by_fact")):
        out += [f"## {title}", "", "| | accuracy | wrong | refused | n |", "|---|---|---|---|---|"]
        for g, v in rep[key].items():
            if v["n"]:
                out.append(
                    f"| {g} | {pct(v['accuracy'])} | {pct(v['wrong'])} | {pct(v['refused'])} | {v['n']} |"
                )
        out.append("")
    bad = [r for r in rep["rows"] if r["outcome"] in ("wrong", "refused", "false_answer")]
    out += [f"## Failures (first {min(len(bad), max_failures)} of {len(bad)})", ""]
    for r in bad[:max_failures]:
        out.append(
            f"- `{r['doc_id']}` {r['style']}/{r['fmt']} **{r['outcome']}** - {r['question']} "
            f"-> {r['answer'][:160]!r}"
        )
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--docs", type=int, default=24)
    ap.add_argument("--base-index", default=None, help="index to copy as background (e.g. data/eval_index)")
    ap.add_argument("--out", default="eval/upload_bench")
    ap.add_argument("--keep-docs", default=None, help="folder to keep the generated documents in")
    ap.add_argument("--holdout", action="store_true", help="use the held-out question paraphrases")
    ap.add_argument("--calibrate", action="store_true", help="gate off; print a threshold sweep")
    ap.add_argument("--min-accuracy", type=float, default=None, help="exit 1 below this answer accuracy")
    ap.add_argument("--min-refusal", type=float, default=None, help="exit 1 below this correct-refusal rate")
    a = ap.parse_args(argv)
    rep = run(
        a.seed,
        a.docs,
        Path(a.base_index) if a.base_index else None,
        Path(a.keep_docs) if a.keep_docs else None,
        holdout=a.holdout,
        calibrate=a.calibrate,
    )
    if a.calibrate:
        table = sweep(rep["rows"])
        rep["calibration"] = {"sweep": table, "recommended": recommend(table)}
        for r in table:
            print(r)
        print("recommended", rep["calibration"]["recommended"])
    rep["meta"]["holdout_questions"] = a.holdout
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"seed{a.seed}" + ("_holdout" if a.holdout else "") + ("_calibration" if a.calibrate else "")
    (out / f"{stem}.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    (out / f"{stem}.md").write_text(to_markdown(rep), encoding="utf-8")
    s = rep["summary"]
    print(json.dumps(s, indent=1))
    ok = (a.min_accuracy is None or (s["answer_accuracy"] or 0) >= a.min_accuracy) and (
        a.min_refusal is None or (s["refusal_correct_unanswerable"] or 0) >= a.min_refusal
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
