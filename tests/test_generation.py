import uuid
from datetime import UTC, datetime

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from mortgage_rag.generation.citations import (
    CitationVerifier,
    claim_for_quote,
    lexical_entailment,
    llm_entailment,
    nli_entailment,
    quote_match_score,
)
from mortgage_rag.generation.structured import invoke_structured
from mortgage_rag.llm.extractive import ExtractiveChatModel
from mortgage_rag.llm.factory import get_chat_model
from mortgage_rag.llm.prompts import (
    classify_prompt,
    format_context,
    qa_prompt,
    reduce_prompt,
    summarize_prompt,
)
from mortgage_rag.schemas.answers import NO_ANSWER_TEXT, LLMAnswer, LLMCitation
from mortgage_rag.schemas.metadata import ChunkMetadata, make_chunk_id

DID = uuid.uuid4()


def _meta(page=2, idx=0):
    return ChunkMetadata(
        document_id=DID,
        loan_file_id="LF-1",
        filename="la.pdf",
        document_type="loan_agreement",
        upload_timestamp=datetime.now(UTC),
        chunk_id=make_chunk_id(DID, page, idx),
        chunk_index=idx,
        page_number=page,
        section_title="12. BALLOON PAYMENT",
        char_start=0,
        char_end=10,
        source_type="native_text",
        embedding_model="m",
    )


TEXT = "THIS LOAN IS PAYABLE IN FULL ON 2031-06-01. Borrower will owe a balloon payment of approximately $518,674.00."


def test_quote_match_and_claims():
    assert quote_match_score("balloon payment of  approximately", TEXT) == 100
    assert quote_match_score("", TEXT) == 0
    assert quote_match_score("a ballon paymnt of approximately $518,674", TEXT) > 85
    assert quote_match_score("the borrower may prepay without penalty", TEXT) < 70
    assert (
        claim_for_quote("Rate is 6%. A balloon of $518,674 is due.", "balloon payment of $518,674")
        == "A balloon of $518,674 is due."
    )
    assert lexical_entailment("balloon payment of $518,674.00 is owed", TEXT)
    assert not lexical_entailment("the loan has no balloon and is assumable by any buyer", TEXT)
    assert not lexical_entailment("", TEXT)


def test_verifier_flags_each_failure_mode():
    m = _meta()
    retrieved = {m.chunk_id: (TEXT, m)}
    v = CitationVerifier(85, lexical_entailment)
    cites = [
        LLMCitation(
            chunk_id=m.chunk_id, page_number=9, supporting_quote="Borrower will owe a balloon payment"
        ),
        LLMCitation(
            chunk_id=m.chunk_id, page_number=9, supporting_quote="Borrower will owe a balloon payment"
        ),  # dup
        LLMCitation(chunk_id="not-retrieved", supporting_quote="x"),
        LLMCitation(chunk_id=m.chunk_id, supporting_quote="Lender waives all late charges forever"),
    ]
    out = v.verify("Borrower will owe a balloon payment of approximately $518,674.00.", cites, retrieved)
    assert len(out) == 3
    ok, missing, badquote = out
    assert ok.citation_verified and ok.page_number == 2 and ok.filename == "la.pdf"
    assert any("corrected" in r for r in ok.failure_reasons)
    assert not missing.citation_verified and not missing.retrieved
    assert not badquote.citation_verified and "quote not found" in badquote.failure_reasons[0]
    judge_no = CitationVerifier(85, lambda claim, ev: False)
    res = judge_no.verify(
        "x", [LLMCitation(chunk_id=m.chunk_id, supporting_quote="balloon payment")], retrieved
    )[0]
    assert res.entailed is False and not res.citation_verified
    off = CitationVerifier(85, None).verify(
        "x", [LLMCitation(chunk_id=m.chunk_id, supporting_quote="balloon payment")], retrieved
    )[0]
    assert off.citation_verified and off.entailed is None


def test_llm_and_nli_entailment():
    judge = llm_entailment(ExtractiveChatModel())
    assert judge("balloon payment of $518,674.00", TEXT) is True
    assert judge("interest only for ten years", TEXT) is False
    bad = llm_entailment(FakeListChatModel(responses=["nope", "still nope"]))
    assert bad("a", "b") is None

    class Enc:
        def predict(self, pairs):
            return [[0.1, 3.0, 0.2]]

    assert nli_entailment("m", Enc())("c", "e") is True


def test_invoke_structured_repair():
    m = FakeListChatModel(responses=["not json", '{"answer": "ok", "citations": []}'])
    res = invoke_structured(m, qa_prompt, LLMAnswer, question="q", context="c")
    assert res.value is not None and res.value.answer == "ok" and res.error is None
    fenced = FakeListChatModel(responses=['```json\n{"answer": "ok2"}\n```'])
    assert invoke_structured(fenced, qa_prompt, LLMAnswer, question="q", context="c").value.answer == "ok2"


def test_extractive_tasks():
    m = _meta()
    ctx = format_context(
        [
            dict(
                chunk_id=m.chunk_id,
                document_id=str(DID),
                filename="la.pdf",
                page_number=2,
                section_title="12. BALLOON PAYMENT",
                text=TEXT,
            )
        ]
    )
    model = ExtractiveChatModel()
    ans = invoke_structured(
        model, qa_prompt, LLMAnswer, question="What balloon payment will the borrower owe?", context=ctx
    ).value
    assert (
        not ans.insufficient_evidence
        and ans.citations[0].chunk_id == m.chunk_id
        and "$518,674.00" in ans.answer
    )
    none = invoke_structured(
        model, qa_prompt, LLMAnswer, question="Who is the HOA president?", context=ctx
    ).value
    assert none.insufficient_evidence and none.answer == NO_ANSWER_TEXT
    msgs = summarize_prompt.format_messages(focus="balloon payment", loan_file_id="LF-1", context=ctx)
    assert '"summary": "Borrower will owe' in model.invoke(msgs).content
    red = model.invoke(reduce_prompt.format_messages(focus="RESPA", summaries="LF-1: a\nLF-2:"))
    assert "1 of 2 loan files" in red.content
    guide = (
        "- balloon: has balloon (keywords: balloon payment of)\n- none: no balloon (keywords: fully amortize)"
    )
    cls = model.invoke(classify_prompt.format_messages(dimension="balloon", guide=guide, context=ctx))
    assert '"label": "balloon"' in cls.content
    unk = model.invoke(
        classify_prompt.format_messages(dimension="x", guide="- a: b (keywords: zzz)", context=ctx)
    )
    assert '"label": "unknown"' in unk.content
    weird = model.invoke([SystemMessage(content="TASK: dance"), HumanMessage(content="x")])
    assert "unknown task" in weird.content
    assert (
        model.invoke([SystemMessage(content="TASK: qa"), HumanMessage(content="hi")]).usage_metadata[
            "input_tokens"
        ]
        >= 0
    )


def test_factory_offline(settings):
    assert isinstance(get_chat_model(settings), ExtractiveChatModel)
