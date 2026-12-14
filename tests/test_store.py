import uuid
from datetime import UTC, datetime, timedelta

import pytest

from mortgage_rag.schemas.metadata import ChunkMetadata, make_chunk_id
from mortgage_rag.store import DocumentRecord, Store


def _doc(store: Store, status="indexed") -> str:
    did = str(uuid.uuid4())
    store.upsert_document(
        DocumentRecord(
            did,
            "LF-1",
            "a.pdf",
            None,
            "loan_agreement",
            did,
            2,
            status,
            None,
            ["r"],
            datetime.now(UTC).isoformat(),
            "m",
        )
    )
    return did


def test_documents_chunks_and_queue(tmp_path):
    s = Store(tmp_path / "x.db")
    did = _doc(s)
    assert s.get_document(did).flag_reasons == ["r"]
    assert s.find_document_by_sha(did, "m").document_id == did
    meta = ChunkMetadata(
        document_id=did,
        loan_file_id="LF-1",
        filename="a.pdf",
        document_type="loan_agreement",
        upload_timestamp=datetime.now(UTC),
        chunk_id=make_chunk_id(did, 1, 0),
        chunk_index=0,
        page_number=1,
        char_start=0,
        char_end=5,
        source_type="native_text",
        embedding_model="m",
    )
    s.add_chunks([("hello", meta)])
    assert s.get_chunks([meta.chunk_id])[meta.chunk_id][0] == "hello"
    assert len(s.iter_chunks()) == 1 and s.chunk_count() == 1
    v1 = s.index_version()
    s.set_document_status(did, "needs_review")
    assert s.iter_chunks() == [] and s.index_version() != v1
    rid = s.enqueue_review(did, ["low conf"])
    assert s.list_review_queue()[0]["reasons"] == ["low conf"]
    assert s.resolve_review(rid, "approved", "me") == did
    assert s.list_review_queue() == [] and len(s.list_review_queue(include_resolved=True)) == 1
    with pytest.raises(KeyError):
        s.resolve_review(999, "x")
    s.upsert_pages(did, [(1, "native_text", None, 10)])
    assert s.get_pages(did)[0]["char_count"] == 10
    assert s.list_loan_files() == []
    s.delete_chunks(did)
    assert s.chunk_count() == 0


def test_queries_feedback_retention(tmp_path):
    s = Store(tmp_path / "x.db")
    old = (datetime.now(UTC) - timedelta(days=100)).isoformat()
    for qid, ts, na, conf in [("q1", old, True, 0.1), ("q2", datetime.now(UTC).isoformat(), False, 0.9)]:
        s.insert_query(
            {
                "query_id": qid,
                "ts": ts,
                "question": "q",
                "no_answer": na,
                "confidence": conf,
                "latency_total_ms": 1.0,
                "payload": {"a": 1},
            }
        )
    s.add_feedback("q2", -1, "bad")
    with pytest.raises(ValueError):
        s.add_feedback("q2", 0, None)
    assert s.get_query("q2")["payload"] == {"a": 1} and s.get_query("nope") is None
    assert {r["query_id"] for r in s.list_queries(no_answer=True)} == {"q1"}
    assert {r["query_id"] for r in s.list_queries(thumbs_down=True)} == {"q2"}
    assert {r["query_id"] for r in s.list_queries(max_confidence=0.5)} == {"q1"}
    assert len(s.list_feedback("q2")) == 1
    assert s.purge_older_than(90) == 1
    assert [r["query_id"] for r in s.list_queries()] == ["q2"]
    s.add_pii_terms([("Jane Doe", "name")])
    assert s.get_pii_terms() == [("Jane Doe", "name")]
