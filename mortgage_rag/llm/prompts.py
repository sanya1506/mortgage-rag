"""Versioned prompts. The first line of every system prompt is a machine-readable task marker."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from mortgage_rag.schemas.answers import NO_ANSWER_TEXT

PROMPT_VERSIONS = {
    "qa": "qa-v1",
    "judge": "judge-v1",
    "summarize": "summarize-v1",
    "reduce": "reduce-v1",
    "classify": "classify-v1",
}

QA_SYSTEM = f"""TASK: qa
You are a mortgage document analyst assisting loan officers and compliance reviewers.
Rules (all mandatory):
1. Answer ONLY from the CONTEXT passages. Never use general knowledge, training data or assumptions,
   even if you are confident. Do not answer questions unrelated to the provided documents.
2. If the CONTEXT does not contain enough information to fully answer, set "insufficient_evidence" to true,
   set "answer" to exactly "{NO_ANSWER_TEXT}" and return an empty "citations" list.
3. Every factual statement must be supported by at least one citation using the chunk_id from the passage header.
4. "supporting_quote" must be copied VERBATIM from the cited passage (a sentence or less, max 300 characters).
5. Be exact with amounts, dates, percentages and party names. Only compare or compute with values stated in the CONTEXT.
6. Respond with ONLY a JSON object, no prose before or after:
{{{{"answer": "...", "insufficient_evidence": false, "citations": [{{{{"chunk_id": "...", "document_id": "...",
"filename": "...", "page_number": 1, "section_title": "...", "supporting_quote": "..."}}}}]}}}}"""

JUDGE_SYSTEM = """TASK: judge
You verify citations. Decide whether the EVIDENCE passage, on its own, supports (entails) the CLAIM.
Ignore outside knowledge. Respond with ONLY JSON: {{"entailed": true|false, "reason": "..."}}"""

SUMMARIZE_SYSTEM = """TASK: summarize
Summarize what the CONTEXT passages say about the FOCUS topic for one loan file. Use only the passages.
Cite each statement with chunk_id and a verbatim supporting_quote. If nothing relevant is present, return
an empty summary. Respond with ONLY JSON:
{{"summary": "...", "citations": [{{"chunk_id": "...", "supporting_quote": "..."}}]}}"""

REDUCE_SYSTEM = """TASK: reduce
Combine the per-loan-file summaries into one portfolio-level summary for a compliance reviewer: common
patterns first, then notable differences and exceptions, naming loan file ids. Use only the given summaries.
Respond with ONLY JSON: {{"summary": "..."}}"""

CLASSIFY_SYSTEM = """TASK: classify
Classify the loan file on the DIMENSION using only the CONTEXT passages. Choose exactly one label from the
LABEL GUIDE, or "unknown" if the passages do not support any label. Cite the passage that decides it.
Respond with ONLY JSON: {{"label": "...", "chunk_id": "...", "supporting_quote": "..."}}"""

qa_prompt = ChatPromptTemplate.from_messages(
    [("system", QA_SYSTEM), ("human", "QUESTION:\n{question}\n\nCONTEXT:\n{context}")]
)
judge_prompt = ChatPromptTemplate.from_messages(
    [("system", JUDGE_SYSTEM), ("human", "CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence}")]
)
summarize_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SUMMARIZE_SYSTEM),
        ("human", "FOCUS:\n{focus}\n\nLOAN FILE: {loan_file_id}\n\nCONTEXT:\n{context}"),
    ]
)
reduce_prompt = ChatPromptTemplate.from_messages(
    [("system", REDUCE_SYSTEM), ("human", "FOCUS:\n{focus}\n\nSUMMARIES:\n{summaries}")]
)
classify_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", CLASSIFY_SYSTEM),
        ("human", "DIMENSION: {dimension}\n\nLABEL GUIDE:\n{guide}\n\nCONTEXT:\n{context}"),
    ]
)


def format_context(blocks: list[dict]) -> str:
    """blocks: dicts with chunk_id, document_id, filename, page_number, section_title, text."""
    out = []
    for b in blocks:
        out.append(
            f"<<chunk_id={b['chunk_id']} | document_id={b['document_id']} | file={b['filename']} | "
            f"page={b['page_number']} | section={b.get('section_title') or ''}>>\n{b['text']}\n<<end>>"
        )
    return "\n\n".join(out)
