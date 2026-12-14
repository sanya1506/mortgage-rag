"""WeaviateRepository against an in-memory fake client (no running Weaviate needed)."""

import sys
import types
import uuid
from datetime import UTC, datetime

from mortgage_rag.schemas.metadata import ChunkMetadata, make_chunk_id
from mortgage_rag.vectorstore.base import SearchFilter, collection_name, where_clause
from mortgage_rag.vectorstore.weaviate_repo import WeaviateRepository


class _Obj:
    def __init__(self, props, dist):
        self.properties = props
        self.metadata = types.SimpleNamespace(distance=dist)


class _Col:
    def __init__(self):
        self.rows = {}
        self.batch = self
        self.query = self
        self.data = self
        self.aggregate = self
        self.last_filters = None

    def dynamic(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def add_object(self, properties, vector, uuid):
        self.rows[uuid] = (properties, vector)

    def near_vector(self, near_vector, limit, filters, return_metadata):
        self.last_filters = filters
        scored = sorted(
            self.rows.values(), key=lambda r: -sum(a * b for a, b in zip(r[1], near_vector, strict=True))
        )
        return types.SimpleNamespace(
            objects=[
                _Obj(p, 1 - sum(a * b for a, b in zip(v, near_vector, strict=True)))
                for p, v in scored[:limit]
            ]
        )

    def delete_many(self, where):
        self.rows.clear()

    def over_all(self, total_count):
        return types.SimpleNamespace(total_count=len(self.rows))


class _Client:
    def __init__(self):
        self.collections = self
        self.made = {}

    def exists(self, name):
        return name in self.made

    def create(self, name):
        self.made[name] = _Col()

    def get(self, name):
        return self.made[name]


def _install_fake_weaviate_query(monkeypatch):
    class Filter:
        def __init__(self, desc):
            self.desc = desc

        @classmethod
        def by_property(cls, name):
            return types.SimpleNamespace(
                contains_any=lambda v: Filter((name, tuple(v))), equal=lambda v: Filter((name, v))
            )

        @classmethod
        def all_of(cls, parts):
            return Filter(tuple(p.desc for p in parts))

    q = types.ModuleType("weaviate.classes.query")
    q.Filter = Filter
    q.MetadataQuery = lambda distance: None
    for name in ("weaviate", "weaviate.classes"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "weaviate.classes.query", q)


def test_weaviate_repository_roundtrip(monkeypatch):
    _install_fake_weaviate_query(monkeypatch)
    repo = WeaviateRepository("http://x", collection_name("hash-384-v1"), client=_Client())
    did = uuid.uuid4()
    metas = [
        ChunkMetadata(
            document_id=did,
            loan_file_id="LF-1",
            filename="a.pdf",
            document_type="respa",
            upload_timestamp=datetime.now(UTC),
            chunk_id=make_chunk_id(did, 1, i),
            chunk_index=i,
            page_number=1,
            char_start=0,
            char_end=5,
            source_type="native_text",
            embedding_model="m",
        )
        for i in range(2)
    ]
    repo.upsert([m.chunk_id for m in metas], [[1.0, 0.0], [0.0, 1.0]], metas)
    assert repo.count() == 2
    hits = repo.query([1.0, 0.0], 1, SearchFilter(loan_file_ids=("LF-1",), document_types=("respa",)))
    assert hits[0].chunk_id == metas[0].chunk_id and hits[0].score == 1.0
    assert repo.col.last_filters.desc == (("loan_file_id", ("LF-1",)), ("document_type", ("respa",)))
    repo.delete_document(str(did))
    assert repo.count() == 0


def test_where_clause_and_collection_name():
    assert where_clause(None) is None and where_clause(SearchFilter()) is None
    assert where_clause(SearchFilter(document_ids=("d",))) == {"document_id": {"$in": ["d"]}}
    assert "$and" in where_clause(SearchFilter(loan_file_ids=("a",), document_types=("b",)))
    assert collection_name("BAAI/bge-large-en-v1.5") == "chunks_baai_bge_large_en_v1_5"
