"""SQLite store for documents, chunk texts, review queue, query logs and feedback."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mortgage_rag.schemas.metadata import ChunkMetadata

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    loan_file_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    path TEXT,
    document_type TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    ocr_doc_confidence REAL,
    flag_reasons TEXT NOT NULL DEFAULT '[]',
    upload_timestamp TEXT NOT NULL,
    embedding_model TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_documents_sha ON documents(sha256, embedding_model);
CREATE INDEX IF NOT EXISTS ix_documents_loan ON documents(loan_file_id);
CREATE TABLE IF NOT EXISTS pages (
    document_id TEXT NOT NULL,
    page_number INTEGER NOT NULL,
    source_type TEXT NOT NULL,
    ocr_confidence REAL,
    char_count INTEGER NOT NULL,
    PRIMARY KEY (document_id, page_number)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    loan_file_id TEXT NOT NULL,
    document_type TEXT NOT NULL,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(document_id);
CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL,
    reasons TEXT NOT NULL,
    created_at TEXT NOT NULL,
    resolved_at TEXT,
    resolution TEXT,
    reviewer TEXT
);
CREATE TABLE IF NOT EXISTS queries (
    query_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    session_id TEXT,
    question TEXT NOT NULL,
    no_answer INTEGER NOT NULL,
    confidence REAL NOT NULL,
    latency_total_ms REAL NOT NULL,
    model TEXT,
    prompt_version TEXT,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_queries_ts ON queries(ts);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id TEXT NOT NULL REFERENCES queries(query_id),
    ts TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    comment TEXT
);
CREATE TABLE IF NOT EXISTS pii_terms (
    term TEXT PRIMARY KEY,
    kind TEXT NOT NULL
);
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass
class DocumentRecord:
    document_id: str
    loan_file_id: str
    filename: str
    path: str | None
    document_type: str
    sha256: str
    page_count: int
    status: str
    ocr_doc_confidence: float | None
    flag_reasons: list[str]
    upload_timestamp: str
    embedding_model: str


class Store:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def close(self) -> None:
        self._conn.close()

    # ---------------------------------------------------------------- documents
    def upsert_document(self, rec: DocumentRecord) -> None:
        with self.tx() as c:
            c.execute(
                """INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    rec.document_id,
                    rec.loan_file_id,
                    rec.filename,
                    rec.path,
                    rec.document_type,
                    rec.sha256,
                    rec.page_count,
                    rec.status,
                    rec.ocr_doc_confidence,
                    json.dumps(rec.flag_reasons),
                    rec.upload_timestamp,
                    rec.embedding_model,
                ),
            )

    def _row_to_doc(self, row: sqlite3.Row) -> DocumentRecord:
        d = dict(row)
        d["flag_reasons"] = json.loads(d["flag_reasons"])
        return DocumentRecord(**d)

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
        return self._row_to_doc(row) if row else None

    def find_document_by_sha(self, sha256: str, embedding_model: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE sha256=? AND embedding_model=?", (sha256, embedding_model)
            ).fetchone()
        return self._row_to_doc(row) if row else None

    def list_documents(
        self, status: str | None = None, loan_file_id: str | None = None
    ) -> list[DocumentRecord]:
        sql, args = "SELECT * FROM documents WHERE 1=1", []
        if status:
            sql += " AND status=?"
            args.append(status)
        if loan_file_id:
            sql += " AND loan_file_id=?"
            args.append(loan_file_id)
        sql += " ORDER BY loan_file_id, filename"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [self._row_to_doc(r) for r in rows]

    def list_loan_files(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT loan_file_id FROM documents WHERE status='indexed' ORDER BY loan_file_id"
            ).fetchall()
        return [r[0] for r in rows]

    def set_document_status(self, document_id: str, status: str) -> None:
        with self.tx() as c:
            c.execute("UPDATE documents SET status=? WHERE document_id=?", (status, document_id))

    def upsert_pages(self, document_id: str, pages: Iterable[tuple[int, str, float | None, int]]) -> None:
        with self.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?)",
                [(document_id, p, s, conf, n) for p, s, conf, n in pages],
            )

    def get_pages(self, document_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM pages WHERE document_id=? ORDER BY page_number", (document_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------- chunks
    def add_chunks(self, items: Iterable[tuple[str, ChunkMetadata]]) -> int:
        rows = [
            (m.chunk_id, str(m.document_id), m.loan_file_id, m.document_type.value, text, m.model_dump_json())
            for text, m in items
        ]
        with self.tx() as c:
            c.executemany("INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?)", rows)
        return len(rows)

    def delete_chunks(self, document_id: str) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))

    def get_chunks(self, chunk_ids: Iterable[str]) -> dict[str, tuple[str, ChunkMetadata]]:
        ids = list(chunk_ids)
        if not ids:
            return {}
        out: dict[str, tuple[str, ChunkMetadata]] = {}
        with self._lock:
            for i in range(0, len(ids), 500):
                part = ids[i : i + 500]
                q = f"SELECT chunk_id, text, metadata FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})"
                for row in self._conn.execute(q, part):
                    out[row[0]] = (row[1], ChunkMetadata.model_validate_json(row[2]))
        return out

    def iter_chunks(self, document_ids: list[str] | None = None) -> list[tuple[str, str, ChunkMetadata]]:
        sql = (
            "SELECT c.chunk_id, c.text, c.metadata FROM chunks c JOIN documents d "
            "ON c.document_id = d.document_id WHERE d.status='indexed'"
        )
        args: list[Any] = []
        if document_ids:
            sql += f" AND c.document_id IN ({','.join('?' * len(document_ids))})"
            args.extend(document_ids)
        sql += " ORDER BY c.document_id, c.chunk_id"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [(r[0], r[1], ChunkMetadata.model_validate_json(r[2])) for r in rows]

    def chunk_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def index_version(self) -> str:
        """Cheap fingerprint of the indexed corpus, used to invalidate the BM25 cache."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(MAX(c.rowid),0) FROM chunks c JOIN documents d "
                "ON c.document_id=d.document_id WHERE d.status='indexed'"
            ).fetchone()
            n_docs = self._conn.execute("SELECT COUNT(*) FROM documents WHERE status='indexed'").fetchone()[0]
        return f"{row[0]}:{row[1]}:{n_docs}"

    # ------------------------------------------------------------- review queue
    def enqueue_review(self, document_id: str, reasons: list[str]) -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO review_queue(document_id, reasons, created_at) VALUES (?,?,?)",
                (document_id, json.dumps(reasons), utcnow().isoformat()),
            )
            return int(cur.lastrowid or 0)

    def list_review_queue(self, include_resolved: bool = False) -> list[dict[str, Any]]:
        sql = (
            "SELECT q.*, d.filename, d.loan_file_id, d.ocr_doc_confidence FROM review_queue q "
            "JOIN documents d ON d.document_id=q.document_id"
        )
        if not include_resolved:
            sql += " WHERE q.resolved_at IS NULL"
        sql += " ORDER BY q.created_at"
        with self._lock:
            rows = self._conn.execute(sql).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d["reasons"])
            out.append(d)
        return out

    def resolve_review(self, review_id: int, resolution: str, reviewer: str | None = None) -> str:
        with self.tx() as c:
            row = c.execute("SELECT document_id FROM review_queue WHERE id=?", (review_id,)).fetchone()
            if row is None:
                raise KeyError(f"review item {review_id} not found")
            c.execute(
                "UPDATE review_queue SET resolved_at=?, resolution=?, reviewer=? WHERE id=?",
                (utcnow().isoformat(), resolution, reviewer, review_id),
            )
            return str(row[0])

    # ------------------------------------------------------------ query logging
    def insert_query(self, row: dict[str, Any]) -> None:
        with self.tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO queries VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    row["query_id"],
                    row["ts"],
                    row.get("session_id"),
                    row["question"],
                    int(row["no_answer"]),
                    float(row["confidence"]),
                    float(row["latency_total_ms"]),
                    row.get("model"),
                    row.get("prompt_version"),
                    json.dumps(row["payload"]),
                ),
            )

    def get_query(self, query_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM queries WHERE query_id=?", (query_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        return d

    def list_queries(
        self,
        *,
        no_answer: bool | None = None,
        max_confidence: float | None = None,
        thumbs_down: bool = False,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT q.*, (SELECT MIN(rating) FROM feedback f WHERE f.query_id=q.query_id) AS min_rating, "
            "(SELECT group_concat(comment, ' | ') FROM feedback f WHERE f.query_id=q.query_id) AS comments "
            "FROM queries q WHERE 1=1"
        )
        args: list[Any] = []
        conds = []
        if no_answer is not None:
            conds.append("q.no_answer=?")
            args.append(int(no_answer))
        if max_confidence is not None:
            conds.append("q.confidence<?")
            args.append(max_confidence)
        if thumbs_down:
            conds.append("EXISTS (SELECT 1 FROM feedback f WHERE f.query_id=q.query_id AND f.rating=-1)")
        if conds:
            sql += " AND (" + " OR ".join(conds) + ")"
        sql += " ORDER BY q.ts DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d["payload"])
            out.append(d)
        return out

    def add_feedback(self, query_id: str, rating: int, comment: str | None) -> None:
        if rating not in (-1, 1):
            raise ValueError("rating must be +1 or -1")
        with self.tx() as c:
            c.execute(
                "INSERT INTO feedback(query_id, ts, rating, comment) VALUES (?,?,?,?)",
                (query_id, utcnow().isoformat(), rating, comment),
            )

    def list_feedback(self, query_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM feedback WHERE query_id=?", (query_id,)).fetchall()
        return [dict(r) for r in rows]

    def purge_older_than(self, days: int) -> int:
        cutoff = (utcnow() - timedelta(days=days)).isoformat()
        with self.tx() as c:
            c.execute(
                "DELETE FROM feedback WHERE query_id IN (SELECT query_id FROM queries WHERE ts < ?)",
                (cutoff,),
            )
            cur = c.execute("DELETE FROM queries WHERE ts < ?", (cutoff,))
            return cur.rowcount

    # ---------------------------------------------------------------- PII terms
    def add_pii_terms(self, terms: Iterable[tuple[str, str]]) -> None:
        with self.tx() as c:
            c.executemany("INSERT OR IGNORE INTO pii_terms VALUES (?,?)", list(terms))

    def get_pii_terms(self) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._conn.execute("SELECT term, kind FROM pii_terms").fetchall()
        return [(r[0], r[1]) for r in rows]
