"""Upload benchmark: generator ground truth, grader, OCR text repairs, calibration sweep, small end-to-end run."""

from __future__ import annotations

import json
import random

import numpy as np
import pymupdf
import pytest

from mortgage_rag.evaluation.upload_bench import contains_fact, numbers_in, recommend, run, sweep
from mortgage_rag.ingestion.convert import to_pdf
from mortgage_rag.ingestion.ocr import fix_digits, split_words
from mortgage_rag.llm.extractive import expected_types, has_type
from mortgage_rag.synthetic.varied import (
    FORMATS,
    HOLDOUT_QUESTIONS,
    QUESTIONS,
    STYLES,
    Fact,
    blocks_for,
    facts_of,
    generate,
    make_facts,
)


def test_grader_formats():
    assert contains_fact("a yearly rate of 6.5%", Fact("r", "percent", 6.5))
    assert not contains_fact("Loan Estimate was 6.75%", Fact("r", "percent", 6.5))
    assert contains_fact("USD 473,400.00", Fact("m", "money", 473400.0))
    for text in ("1 October 2026", "10/01/2026", "October 1, 2026", "2026-10-01"):
        assert contains_fact(text, Fact("d", "date", "2026-10-01")), text
    assert contains_fact("360 monthly periods", Fact("t", "number", 30.0, alts=[360.0]))
    # numbers inside dates never count as a value
    assert not contains_fact("due 2026-10-01", Fact("g", "number", 10.0))
    assert numbers_in("$3,529.54, 6.5% on October 1, 2026 after 15 days") == [3529.54, 6.5, 15.0]


@pytest.mark.parametrize("style", STYLES)
def test_every_fact_is_written_into_every_style(style, tmp_path):
    rng = random.Random(3)
    f = make_facts(rng)
    text = "\n".join(str(v) for _, v in blocks_for(style, f, rng))
    missing = [k for k, fact in facts_of(f).items() if not contains_fact(text, fact)]
    assert not missing


def test_generate_covers_styles_formats_and_holdout(tmp_path):
    docs = generate(tmp_path, n_docs=len(STYLES) * 2, seed=5)
    assert {d.style for d in docs} == set(STYLES)
    assert len({d.fmt for d in docs}) >= 4 and {d.fmt for d in docs} <= set(FORMATS)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest) == len(docs) and all((tmp_path / d.filename).exists() for d in docs)
    held = generate(tmp_path / "h", n_docs=1, seed=5, holdout=True)[0]
    asked = {q["question"] for q in held.questions if q["fact"]}
    assert asked == {q for v in HOLDOUT_QUESTIONS.values() for q in v}
    assert not asked & {q for v in QUESTIONS.values() for q in v}  # held-out wording never used for tuning


def test_ocr_text_repairs():
    assert fix_digits("USD 450.000.00") == "USD 450,000.00"
    assert fix_digits("term is 2o years, 5.ooo%") == "term is 20 years, 5.000%"
    assert fix_digits("made on August 6. 2026") == "made on August 6, 2026"
    assert fix_digits("Inc. Io") == "Inc. Io"  # letters stay letters outside numbers


def test_split_words_cuts_at_gaps():
    line = np.full((40, 400, 3), 255, dtype=np.uint8)
    for x0, x1 in ((10, 90), (130, 220), (260, 390)):  # three "words" separated by blank gaps
        line[10:30, x0:x1] = 0
    spans = split_words(line)
    assert len(spans) == 3 and spans[0][0] <= 10 and spans[-1][1] >= 390


def test_answer_types():
    assert expected_types("When does the loan mature?") == {"date"}
    assert expected_types("What is the prepayment penalty clause for LF-1001?") == {"value"}
    assert "none" in expected_types("Is there a prepayment penalty?")
    assert expected_types("Who is the lender?") == {"name"}
    assert has_type('between Quinn Marchetti ("Borrower")', {"name"})
    assert not has_type("Borrower will pay principal and interest", {"name"})


def test_sweep_and_recommend():
    rows = [
        {"fact": "a", "outcome": "correct", "confidence": 0.9},
        {"fact": "a", "outcome": "correct", "confidence": 0.4},
        {"fact": "a", "outcome": "wrong", "confidence": 0.2},
        {"fact": None, "outcome": "false_answer", "confidence": 0.1},
        {"fact": None, "outcome": "refused_ok", "confidence": 0.5},
    ]
    table = sweep(rows, [0.0, 0.3, 0.5])
    assert [r["accuracy"] for r in table] == [round(2 / 3, 4), round(2 / 3, 4), round(1 / 3, 4)]
    assert table[0]["correct_refusal"] == 0.5 and table[1]["correct_refusal"] == 1.0
    assert recommend(table, min_refusal=1.0)["threshold"] == 0.3


def test_converted_image_formats_open(tmp_path):
    docs = generate(tmp_path, n_docs=6, seed=9)
    for d in docs:
        with pymupdf.open(to_pdf(tmp_path / d.filename)) as pdf:
            assert pdf.page_count >= 1


def test_small_end_to_end_run(indexed_dir, monkeypatch):
    """Text formats only (no OCR, fast): every fact is readable, answers are graded, refusals hold."""
    from mortgage_rag.config import reset_settings_cache

    for k, v in indexed_dir.model_dump().items():
        if v is not None:
            monkeypatch.setenv(k.upper(), str(v))
    reset_settings_cache()
    monkeypatch.setattr("mortgage_rag.synthetic.varied.FORMATS", ("pdf", "docx", "txt", "md"))
    rep = run(seed=11, n_docs=4, base_index=indexed_dir.data_dir)
    s = rep["summary"]
    assert rep["meta"]["docs"] == 4 and s["answerable"] == 4 * sum(map(len, QUESTIONS.values()))
    assert s["facts_in_extracted_text"] == 1.0
    assert s["refusal_correct_unanswerable"] >= 0.9
    assert s["answer_accuracy"] >= 0.4  # regression floor for the offline engine on text formats
    reset_settings_cache()
