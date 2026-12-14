"""Optional real RAGAS evaluation (``EVAL_RAGAS_MODE=ragas``): needs ``pip install .[eval]`` and an LLM key."""

from __future__ import annotations

from typing import Any


def run_ragas(rows: list[dict[str, Any]]) -> dict[str, float]:  # pragma: no cover - needs network + keys
    """rows: question, answer, contexts (list[str]), reference (str). Returns metric -> mean score."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    ds = Dataset.from_list(
        [
            {
                "question": r["question"],
                "answer": r["answer"],
                "contexts": r["contexts"],
                "ground_truth": r["reference"],
            }
            for r in rows
        ]
    )
    res = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
    df = res.to_pandas()
    return {
        m: float(df[m].mean())
        for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    }
