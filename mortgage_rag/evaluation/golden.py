"""Golden Q&A set built deterministically from the synthetic corpus manifest (gold pages included)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

STATUS_WORD = {
    "current": "Current",
    "delinquent": "Delinquent",
    "default": "In Default",
    "paid_off": "Paid in Full",
}


class GoldPage(BaseModel):
    filename: str
    page: int


class GoldenItem(BaseModel):
    id: str
    question: str
    type: Literal["answerable", "multi_doc", "unanswerable"]
    loan_file_id: str | None = None
    gold: list[GoldPage] = Field(default_factory=list)
    gold_mode: Literal["any", "all"] = "any"
    answer_contains: list[str] = Field(default_factory=list)
    reference_answer: str = ""


def _m(x: float) -> str:
    return f"${x:,.2f}"


def build_golden(manifest: dict[str, Any]) -> list[GoldenItem]:
    lfs = {x["loan_file_id"]: x for x in manifest["loan_files"]}
    items: list[GoldenItem] = []

    def gp(lf: dict, fact: str) -> GoldPage:
        return GoldPage(**lf["pages"][fact])

    def add(
        kind: str,
        lf_id: str | None,
        q: str,
        gold: list[GoldPage],
        contains: list[str],
        ref: str,
        mode: str = "any",
    ) -> None:
        items.append(
            GoldenItem(
                id=f"g{len(items) + 1:03d}",
                question=q,
                type=kind,
                loan_file_id=lf_id,  # type: ignore[arg-type]
                gold=gold,
                gold_mode=mode,
                answer_contains=contains,
                reference_answer=ref,
            )
        )  # type: ignore[arg-type]

    for lf_id in ("LF-1002", "LF-1005", "LF-1001", "LF-1003"):
        lf = lfs[lf_id]
        if lf["has_prepayment_penalty"]:
            c, ref = ["prepayment penalty equal to three percent (3%)"], "3%/2%/1% penalty in years 1-3."
        else:
            c, ref = (
                ["without paying any prepayment charge"],
                "No prepayment penalty; prepayment allowed without charge.",
            )
        add(
            "answerable",
            lf_id,
            f"What is the prepayment penalty clause in the loan agreement for {lf_id}?",
            [gp(lf, "prepayment")],
            c,
            ref,
        )
    for lf_id in ("LF-1006", "LF-1012", "LF-1004", "LF-1008"):
        lf = lfs[lf_id]
        if lf["has_balloon"]:
            c, ref = (
                [_m(lf["balloon_amount"])],
                f"Yes, balloon of {_m(lf['balloon_amount'])} due {lf['balloon_due']}.",
            )
        else:
            c, ref = ["fully amortize"], "No balloon payment; the loan fully amortizes."
        add(
            "answerable",
            lf_id,
            f"Does the loan agreement for {lf_id} require a balloon payment?",
            [gp(lf, "balloon")],
            c,
            ref,
        )
    singles = [
        (
            "appraised_value",
            "What is the appraised value of the subject property for {lf}?",
            lambda lf: [_m(lf["appraised_value"])],
            ("LF-1004", "LF-1009"),
        ),
        (
            "interest",
            "What is the interest rate on the loan for {lf}?",
            lambda lf: [f"{lf['interest_rate']:.3f}%"],
            ("LF-1003", "LF-1011"),
        ),
        (
            "status",
            "What is the loan servicing account status for {lf}?",
            lambda lf: [STATUS_WORD[lf["loan_status"]]],
            ("LF-1004", "LF-1005"),
        ),
        (
            "title_amount",
            "What is the proposed title insurance policy amount for {lf}?",
            lambda lf: [_m(lf["title_policy_amount"])],
            ("LF-1007", "LF-1010"),
        ),
        (
            "servicing",
            "Which company will service the loan for {lf} after the servicing transfer?",
            lambda lf: [lf["servicer"]],
            ("LF-1002", "LF-1008"),
        ),
        ("late_charge", "What is the late charge for {lf}?", lambda lf: ["5.000%"], ("LF-1006", "LF-1012")),
    ]
    for fact, tmpl, contains, ids in singles:
        for lf_id in ids:
            lf = lfs[lf_id]
            c = contains(lf)
            add("answerable", lf_id, tmpl.format(lf=lf_id), [gp(lf, fact)], c, "; ".join(c))
    for lf_id in ("LF-1001", "LF-1010"):
        lf = lfs[lf_id]
        add(
            "multi_doc",
            lf_id,
            f"What is the appraised value in the appraisal report and the purchase price per sales contract in the "
            f"loan agreement underwriting summary for {lf_id}?",
            [gp(lf, "appraised_value"), gp(lf, "underwriting")],
            [_m(lf["appraised_value"]), _m(lf["sale_price"])],
            f"Appraised {_m(lf['appraised_value'])}; purchase price {_m(lf['sale_price'])}.",
            "all",
        )
    for lf_id in ("LF-1003", "LF-1011"):
        lf = lfs[lf_id]
        add(
            "multi_doc",
            lf_id,
            f"What monthly escrow payment is stated in the RESPA escrow account disclosure and in the loan "
            f"agreement escrow items section for {lf_id}?",
            [gp(lf, "escrow_respa"), gp(lf, "escrow_agreement")],
            [_m(lf["escrow_monthly"])],
            f"{_m(lf['escrow_monthly'])} in both documents.",
            "all",
        )
    for lf_id in ("LF-1005", "LF-1009"):
        lf = lfs[lf_id]
        add(
            "multi_doc",
            lf_id,
            f"What is the principal loan amount in the loan agreement and the proposed title policy amount in the "
            f"title commitment for {lf_id}?",
            [gp(lf, "loan_amount"), gp(lf, "title_amount")],
            [_m(lf["loan_amount"])],
            f"Both {_m(lf['loan_amount'])}.",
            "all",
        )
    for q, lf_id in [
        ("What is the capital of France?", None),
        ("Who won the 2018 FIFA World Cup?", None),
        ("What is the current national average 30-year mortgage rate this week?", None),
        ("What is the borrower's monthly HOA fee for LF-1001?", "LF-1001"),
        ("What is the flood zone designation for LF-1003?", "LF-1003"),
        ("What is the borrower's annual salary for LF-1006?", "LF-1006"),
        ("Who is the listing real estate agent for LF-1004?", "LF-1004"),
        ("What pet restrictions apply to the property in LF-1008?", "LF-1008"),
    ]:
        add(
            "unanswerable", lf_id, q, [], [], "I couldn't find sufficient evidence in the uploaded documents."
        )
    return items


def write_golden(items: list[GoldenItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(i.model_dump_json() for i in items) + "\n", encoding="utf-8")


def load_golden(path: Path) -> list[GoldenItem]:
    return [
        GoldenItem.model_validate_json(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


if __name__ == "__main__":  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--out", default="eval/golden.jsonl")
    a = ap.parse_args()
    manifest = json.loads((Path(a.corpus) / "manifest.json").read_text(encoding="utf-8"))
    gold = build_golden(manifest)
    write_golden(gold, Path(a.out))
    print(f"wrote {len(gold)} golden items to {a.out}")
