"""Deterministic offline chat model (CI / tests / no-key demos).

Implements the same prompt contract as the real providers (reads the task marker, context blocks and
question from the messages, returns JSON), using sentence-level lexical matching. It is a test double
for the pipeline, not a substitute for GPT-4 / LLaMA 3 / Gemini answer quality.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from mortgage_rag.retrieval.text import has_term, query_terms, split_sentences, terms
from mortgage_rag.schemas.answers import NO_ANSWER_TEXT

BLOCK_RE = re.compile(
    r"<<chunk_id=(?P<cid>[^|]+?) \| document_id=(?P<did>[^|]*?) \| file=(?P<file>[^|]*?) \| page=(?P<page>\d+) \| "
    r"section=(?P<sec>[^>]*)>>\n(?P<text>.*?)\n<<end>>",
    re.S,
)


def _coverage(q: list[str], text: str, weight: Callable[[str], float] | None = None) -> float:
    """Share of question terms (or their domain synonyms) present in text, optionally IDF-weighted."""
    if not q:
        return 0.0
    t = set(terms(text))
    w = weight or (lambda _: 1.0)
    return sum(w(x) for x in q if has_term(x, t)) / sum(w(x) for x in q)


def _is_fragment(sent: str, si: int, n: int) -> bool:
    """A sentence cut by a chunk boundary: starts lowercase (first) or lacks an ending (last)."""
    if si == 0 and sent[:1].islower():
        return True
    return si == n - 1 and not re.search(r"[.!?:;)\]\"|]$", sent) and len(sent.split()) > 3


# Questions asking for a value, and sentences that state one (amount, percentage, date, count).
_MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
# Answer types: what kind of value the question asks for, and how to recognise it in a sentence.
ANSWER_TYPES: dict[str, re.Pattern[str]] = {
    "date": re.compile(
        rf"\b{_MONTHS}\s+\d{{1,2}},?\s+\d{{4}}|\b\d{{1,2}}\s+{_MONTHS}\s+\d{{4}}|\b\d{{4}}-\d{{2}}-\d{{2}}|\b\d{{1,2}}/\d{{1,2}}/\d{{4}}"
    ),
    "money": re.compile(
        r"(?:\$|\bUSD\s?)\s?\d[\d,]*(?:\.\d{2})?|\b\d[\d,]*\.\d{2}\s*(?:dollars|USD)\b", re.I
    ),
    "percent": re.compile(r"\d(?:\.\d+)?\s?(?:%|percent\b)", re.I),
    "days": re.compile(r"\b\d{1,3}\s+(?:calendar\s+|business\s+)?days?\b", re.I),
    "years": re.compile(
        r"\b\d{1,3}\s*(?:-\s*)?years?\b|\b\d{2,3}\s+(?:monthly\s+)?(?:payments|periods|months)\b", re.I
    ),
    "name": re.compile(
        r"\(\s*(?:the\s+)?\"(?:Lender|Borrower)\"\s*\)|\b(?:Inc|LLC|N\.A|Bank|Company|Co|Corporation|Union|Association)\b|"
        r"^\|?\s*(?:Lender|Borrower)\s*[:|]\s*[A-Z]|\b(?:Prepared for|between|by)\s+[A-Z][a-z]+\s+[A-Z]|Dear\s+[A-Z]"
    ),
    "address": re.compile(
        r"\b\d{2,6}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:St|Ave|Rd|Dr|Ln|Blvd|Ct|Way|Pl|Ter|Cir)\b"
    ),
    "law": re.compile(r"\blaws?\s+of\b|\bgoverned\b|\bGoverning law\b", re.I),
    # soft preference for operative sentences (the ones stating a figure) when the wording is asked for
    "value": re.compile(r"\d|\$|\bpercent\b", re.I),
    # "there is no such charge" is an answer to "is there a penalty / fee?"
    "none": re.compile(
        r"\b(without|no|none|not subject to|free of)\b[^.]{0,60}\b(penalt\w*|premium|charges?|fees?)?", re.I
    ),
}
# (question pattern, accepted answer types); first match wins
QUESTION_TYPES: list[tuple[re.Pattern[str], set[str]]] = [
    # asks for wording, not a value
    (re.compile(r"\b(clause|provision|section|wording|describe|explain|summari[sz]e)\b", re.I), {"value"}),
    (re.compile(r"\b(law|laws|jurisdiction|govern\w*)\b", re.I), {"law"}),
    (re.compile(r"\b(when|what date|which date|date|mature|maturity|start)\b", re.I), {"date"}),
    (re.compile(r"\b(how many days|grace)\b", re.I), {"days"}),
    (re.compile(r"\b(how many years|how long|term)\b", re.I), {"years"}),
    (re.compile(r"\b(rate|percent|percentage)\b", re.I), {"percent"}),
    (re.compile(r"\blate\b", re.I), {"percent", "money"}),
    (re.compile(r"\b(penalty|prepay\w*|pay\w* off|early)\b", re.I), {"percent", "money", "none"}),
    (re.compile(r"\bcharges?\b", re.I), {"percent", "money"}),
    (re.compile(r"\b(who|name|company|institution)\b", re.I), {"name"}),
    (re.compile(r"\b(where|address|located|secures?)\b", re.I), {"address"}),
    (re.compile(r"\b(how much|how big|amount|fee|price|value|payment|credit|concession|coverage|cost|escrow|insurance)\b", re.I), {"money"}),
]  # fmt: skip


# Statements that a value does NOT apply (superseded / estimate-only); demoted unless asked about.
NOT_OPERATIVE = re.compile(
    r"\b(superseded|no longer|replaced by|is not a representation|for convenience only)\b", re.I
)


def expected_types(question: str) -> set[str]:
    for rx, types in QUESTION_TYPES:
        if rx.search(question):
            return types
    return set()


def has_type(sent: str, types: set[str]) -> bool:
    return any(ANSWER_TYPES[t].search(sent) for t in types)


def _field(text: str, name: str) -> str:
    m = re.search(rf"{name}:\s*\n?(.*?)(?:\n\n[A-Z ]+:|\Z)", text, re.S)
    return m.group(1).strip() if m else ""


class ExtractiveChatModel(BaseChatModel):
    min_coverage: float = 0.7
    min_coverage_typed: float = 0.5
    max_quote: int = 300
    # Optional corpus IDF (set by the service): rare question words count more than common ones.
    idf: Callable[[str], float] | None = None

    @property
    def _llm_type(self) -> str:
        return "extractive"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        system = str(messages[0].content)
        human = str(messages[-1].content)
        task = system.split("\n", 1)[0].replace("TASK:", "").strip()
        handler = getattr(self, f"_task_{task}", None)
        payload = handler(human) if handler else {"error": f"unknown task {task}"}
        text = json.dumps(payload)
        n_in = sum(len(str(m.content)) for m in messages) // 4
        msg = AIMessage(
            content=text,
            usage_metadata={
                "input_tokens": n_in,
                "output_tokens": len(text) // 4,
                "total_tokens": n_in + len(text) // 4,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # ----------------------------------------------------------------- tasks
    def _ranked_sentences(
        self, q: list[str], blocks: list[re.Match[str]], types: set[str] | None = None
    ) -> list[tuple[float, int, int, str, float]]:
        """(score, block index, sentence index, sentence, context coverage), best first.

        score = coverage of the question terms by the sentence *in context* (file name + section title +
        sentence) with a small bonus for terms covered by the sentence itself.
        """
        out = []
        w = self._weight
        qpairs = set(itertools.pairwise(q))
        types = types or set()
        for bi, b in enumerate(blocks):
            sec, ctx = b["sec"], f"{b['file'].replace('_', ' ')} {b['sec']}"
            sents = split_sentences(b["text"])
            for si, sent in enumerate(sents):
                short = len(terms(sent)) < 3 and not (types and types != {"value"} and has_type(sent, types))
                if (sec and sent in sec) or short or _is_fragment(sent, si, len(sents)):
                    continue
                own = _coverage(q, sent, w)
                full = _coverage(q, f"{ctx} {sent}")
                if own == 0:  # sentence relevant only through its section/file context: first one only
                    if si > 1:
                        continue
                    full *= 0.9
                phrase = len(qpairs & set(itertools.pairwise(terms(sent)))) / len(qpairs) if qpairs else 0.0
                if types == {"value"}:
                    value = 0.15 if has_type(sent, types) else 0.0
                else:
                    value = (0.3 if has_type(sent, types) else -0.1) if types else 0.0
                if NOT_OPERATIVE.search(sent):
                    value -= 0.25
                brevity = -0.002 * max(0, len(sent.split()) - 25)
                score = full + 0.25 * own + 0.1 * phrase + value + brevity - 0.002 * bi
                out.append((round(score, 6), bi, si, sent, full))
        return sorted(out, key=lambda x: (-x[0], x[1], x[2]))

    def _weight(self, term: str) -> float:
        return max(self.idf(term), 0.1) if self.idf is not None else 1.0

    @staticmethod
    def _cite(b: re.Match[str], quote: str) -> dict[str, Any]:
        return {
            "chunk_id": b["cid"],
            "document_id": b["did"],
            "filename": b["file"],
            "page_number": int(b["page"]),
            "section_title": b["sec"] or None,
            "supporting_quote": quote,
        }

    def _task_qa(self, human: str) -> dict[str, Any]:
        """Greedy evidence cover: add sentences (preferring other passages) until the question is covered."""
        question = _field(human, "QUESTION")
        blocks = list(BLOCK_RE.finditer(human))
        q = query_terms(question)
        types = expected_types(question)
        ranked = self._ranked_sentences(q, blocks, types)
        if not ranked or not q:
            return {"answer": NO_ANSWER_TEXT, "insufficient_evidence": True, "citations": []}

        def covered(bi: int, sent: str) -> set[str]:
            b = blocks[bi]
            t = set(terms(f"{b['file'].replace('_', ' ')} {b['sec']} {sent}"))
            return {x for x in q if has_term(x, t)}

        def need(ch: list[tuple[int, int, str]]) -> float:
            """Coverage required; lower when the lead sentence holds the kind of value asked for."""
            return (
                self.min_coverage_typed if types and ch and has_type(ch[0][2], types) else self.min_coverage
            )

        chosen: list[tuple[int, int, str]] = []
        union: set[str] = set()
        for _, bi, si, sent, _full in ranked:
            gain = covered(bi, sent) - union
            if chosen and (not gain or any(c[0] == bi for c in chosen)):
                continue
            chosen.append((bi, si, sent))
            union |= covered(bi, sent)
            if len(union) / len(q) >= self.min_coverage or len(chosen) == 3:  # keep gathering evidence
                break
        if len(union) / len(q) < need(chosen):
            return {"answer": NO_ANSWER_TEXT, "insufficient_evidence": True, "citations": []}
        answer: list[str] = []
        cites = []
        for n, (bi, si, sent) in enumerate(chosen):
            answer.append(sent)
            sents = split_sentences(blocks[bi]["text"])
            if (
                n == 0
                and si + 1 < len(sents)
                and not sents[si + 1].startswith("|")
                and _coverage(q, sents[si + 1]) > 0
            ):
                answer.append(sents[si + 1])
            cites.append(self._cite(blocks[bi], sent[: self.max_quote]))
        return {"answer": " ".join(answer), "insufficient_evidence": False, "citations": cites}

    def _task_judge(self, human: str) -> dict[str, Any]:
        claim, evidence = _field(human, "CLAIM"), _field(human, "EVIDENCE")
        ct = list(dict.fromkeys(terms(claim)))
        cov = _coverage(ct, evidence)
        return {"entailed": cov >= 0.6, "reason": f"lexical coverage {cov:.2f}"}

    def _task_summarize(self, human: str) -> dict[str, Any]:
        q = query_terms(_field(human, "FOCUS"))
        blocks = list(BLOCK_RE.finditer(human))
        picked, cites, used = [], [], set()
        for _, bi, _, sent, full in self._ranked_sentences(q, blocks):
            if full < 0.3 or bi in used or sent.startswith("|"):
                continue
            used.add(bi)
            picked.append(sent)
            cites.append({"chunk_id": blocks[bi]["cid"], "supporting_quote": sent[: self.max_quote]})
            if len(picked) == 3:
                break
        return {"summary": " ".join(picked), "citations": cites}

    def _task_reduce(self, human: str) -> dict[str, Any]:
        lines = [ln for ln in _field(human, "SUMMARIES").splitlines() if ln.strip()]
        focus = _field(human, "FOCUS")
        with_content = [ln for ln in lines if not ln.rstrip().endswith(":")]
        head = f"{focus}: {len(with_content)} of {len(lines)} loan files contain relevant disclosures."
        return {"summary": head + "\n" + "\n".join(f"- {ln}" for ln in with_content)}

    def _task_classify(self, human: str) -> dict[str, Any]:
        guide = _field(human, "LABEL GUIDE")
        blocks = list(BLOCK_RE.finditer(human))
        for line in guide.splitlines():
            m = re.match(r"\s*-?\s*(\w+):.*\(keywords:\s*(.*?)\)", line)
            if not m:
                continue
            label, kws = m.group(1), [k.strip().lower() for k in m.group(2).split(";") if k.strip()]
            for b in blocks:
                for sent in split_sentences(b["text"]):
                    low = sent.lower()
                    if any(k in low for k in kws):
                        return {
                            "label": label,
                            "chunk_id": b["cid"],
                            "supporting_quote": sent[: self.max_quote],
                        }
        return {"label": "unknown", "chunk_id": "", "supporting_quote": ""}
