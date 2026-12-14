"""Deterministic offline chat model (CI / tests / no-key demos).

Implements the same prompt contract as the real providers (reads the task marker, context blocks and
question from the messages, returns JSON), using sentence-level lexical matching. It is a test double
for the pipeline, not a substitute for GPT-4 / LLaMA 3 / Gemini answer quality.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from mortgage_rag.retrieval.text import query_terms, split_sentences, terms
from mortgage_rag.schemas.answers import NO_ANSWER_TEXT

BLOCK_RE = re.compile(
    r"<<chunk_id=(?P<cid>[^|]+?) \| document_id=(?P<did>[^|]*?) \| file=(?P<file>[^|]*?) \| page=(?P<page>\d+) \| "
    r"section=(?P<sec>[^>]*)>>\n(?P<text>.*?)\n<<end>>",
    re.S,
)


def _coverage(q: list[str], text: str) -> float:
    if not q:
        return 0.0
    t = set(terms(text))
    return sum(1 for x in q if x in t) / len(q)


def _field(text: str, name: str) -> str:
    m = re.search(rf"{name}:\s*\n?(.*?)(?:\n\n[A-Z ]+:|\Z)", text, re.S)
    return m.group(1).strip() if m else ""


class ExtractiveChatModel(BaseChatModel):
    min_coverage: float = 0.7
    max_quote: int = 300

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
        self, q: list[str], blocks: list[re.Match[str]]
    ) -> list[tuple[float, int, int, str, float]]:
        """(score, block index, sentence index, sentence, context coverage), best first.

        score = coverage of the question terms by the sentence *in context* (file name + section title +
        sentence) with a small bonus for terms covered by the sentence itself.
        """
        out = []
        for bi, b in enumerate(blocks):
            sec, ctx = b["sec"], f"{b['file'].replace('_', ' ')} {b['sec']}"
            for si, sent in enumerate(split_sentences(b["text"])):
                if (sec and sent in sec) or len(terms(sent)) < 3:
                    continue
                own = _coverage(q, sent)
                full = _coverage(q, f"{ctx} {sent}")
                if own == 0:  # sentence relevant only through its section/file context: first one only
                    if si > 1:
                        continue
                    full *= 0.9
                out.append((round(full + 0.1 * own - 0.002 * bi, 6), bi, si, sent, full))
        return sorted(out, key=lambda x: (-x[0], x[1], x[2]))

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
        ranked = self._ranked_sentences(q, blocks)
        if not ranked or not q:
            return {"answer": NO_ANSWER_TEXT, "insufficient_evidence": True, "citations": []}

        def covered(bi: int, sent: str) -> set[str]:
            b = blocks[bi]
            t = set(terms(f"{b['file'].replace('_', ' ')} {b['sec']} {sent}"))
            return {x for x in q if x in t}

        chosen: list[tuple[int, int, str]] = []
        union: set[str] = set()
        for _, bi, si, sent, _full in ranked:
            gain = covered(bi, sent) - union
            if chosen and (not gain or any(c[0] == bi for c in chosen)):
                continue
            chosen.append((bi, si, sent))
            union |= covered(bi, sent)
            if len(union) / len(q) >= self.min_coverage or len(chosen) == 3:
                break
        if len(union) / len(q) < self.min_coverage:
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
