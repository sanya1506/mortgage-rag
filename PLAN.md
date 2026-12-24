# PLAN — GenAI Document Q&A Chatbot (Mortgage RAG)

## 1. Goals

Grounded, cited Q&A, summarization and cross-document comparison over large mortgage loan
files (loan agreements, RESPA notices, appraisals, title insurance) for loan officers and
compliance teams. Every answer must cite document + page (+ section) or refuse.

## 2. Key decisions (made autonomously, revisit if needed)

| Area | Decision | Why |
|---|---|---|
| Default LLM | **GPT-4 Turbo** (`LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4-turbo`) | Most reliable structured (JSON) output for citations. LLaMA 3 (`ollama`) and Gemini Pro (`gemini`) are drop-in via one `get_chat_model()` factory returning a LangChain `BaseChatModel`. |
| Fully-local profile | `LLM_PROVIDER=ollama`, `EMBEDDING_PROVIDER=bge`, `RERANKER=cross_encoder` | For data-residency deployments: no document text leaves the network. Documented in README. |
| Offline/CI profile | `LLM_PROVIDER=extractive`, `EMBEDDING_PROVIDER=hash`, `RERANKER=lexical` | Deterministic, no keys, no model downloads. Same code path (prompt → chat model → JSON → verification). Used by tests, CI and `make eval`. Never presented as a production model. |
| Embeddings | `openai` → `text-embedding-ada-002` (default) or `bge` → `BAAI/bge-large-en-v1.5` | Model name stored in every chunk's metadata (`embedding_model`); collection name is namespaced by model so vectors of different models never mix. |
| Vector DB | ChromaDB (persistent, default); Weaviate behind the same `VectorRepository` protocol | Repository pattern keeps retrieval code DB-agnostic. |
| Relational store | SQLite (`DATA_DIR/rag.db`): documents, chunks (text store for BM25 + citations), review_queue, queries, feedback, pii_terms | Zero-ops, single file; swap for Postgres later via the same `Store` class. |
| Parsing | PyMuPDF (text + font info for heading detection), pdfplumber (tables, appended as Markdown-ish rows), OCR fallback (Tesseract default, Textract optional) for pages with no text layer | |
| Chunking | Section-first: headings detected per page (font size/bold + numbered/ALL-CAPS regex) → section blocks → `RecursiveCharacterTextSplitter` (paragraph → line → sentence → word). Chunks never cross pages, so every chunk has exactly one page. | Exact page citations. |
| Retrieval | Dense (vector) + sparse (BM25, `rank_bm25`) → Reciprocal Rank Fusion (k=60) → reranker | |
| Reranking | Cohere Rerank (default), cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) local fallback, `lexical` offline. All scores normalised to [0,1] so one `RETRIEVAL_MIN_SCORE` works. | |
| No-answer | If max rerank score < `RETRIEVAL_MIN_SCORE` → skip LLM, return fixed refusal. System prompt also forces refusal. If citation verification strips all citations → refusal. | Never answer from general knowledge. |
| Citations | LLM returns JSON (answer + citations). Verify: (a) chunk retrieved, (b) quote fuzzy-matches chunk (rapidfuzz partial_ratio ≥ `CITATION_MIN_QUOTE_SCORE`), (c) entailment via LLM-as-judge (or lexical/NLI). Canonical metadata (filename/page/section) is overwritten from the chunk store, not trusted from the LLM. `CITATION_POLICY=strip|flag`. | |
| Logging | SQLite `queries` + JSONL structured log; PII redaction/hashing (SSN, account/loan numbers, emails, phones, names from ingested party lists + honorific/role patterns); retention purge; chunk text excluded unless `LOG_INCLUDE_CHUNK_TEXT=true`. | Mortgage data is sensitive. |
| UI | Streamlit multipage: Ask, Use Cases, Ingest, Review Queue, Admin. Gradio not built (optional per brief). | |
| Evaluation | RAGAS when installed and keys are present (`EVAL_RAGAS_MODE=ragas`); otherwise offline re-implementations of the same four metrics (`EVAL_RAGAS_MODE=offline`), clearly labelled in the report. Plus citation metrics, no-answer P/R, hit-rate@k ablation, benchmarks. | CI cannot call paid APIs. |

## 3. Data model

`mortgage_rag/schemas/metadata.py::ChunkMetadata` (single source of truth — see `docs/metadata.md`):
`document_id, loan_file_id, filename, document_type, upload_timestamp, chunk_id
({document_id}:{page}:{chunk_index}), chunk_index, page_number, section_title, char_start,
char_end, source_type, ocr_confidence, embedding_model, schema_version`.

SQLite tables:
- `documents(document_id PK, loan_file_id, filename, document_type, sha256, page_count, status[indexed|needs_review|rejected|failed], ocr_doc_confidence, flag_reasons JSON, upload_timestamp, embedding_model)`
- `pages(document_id, page_number, source_type, ocr_confidence, char_count)`
- `chunks(chunk_id PK, document_id, text, metadata JSON)`
- `review_queue(id, document_id, reasons JSON, created_at, resolved_at, resolution, reviewer)`
- `queries(query_id PK, ts, session_id, question_redacted, payload JSON, no_answer, confidence, latency_total_ms)`
- `feedback(id, query_id FK, ts, rating[+1/-1], comment_redacted)`
- `pii_terms(term_hash PK, kind)` — names harvested at ingestion; stored hashed, matched at redaction time.

## 4. Pipeline

```
PDF → load (PyMuPDF + pdfplumber tables) → OCR pages w/o text layer → clean/normalise
    → quality gate (page/doc OCR confidence) ─┬─ pass → chunk → embed → index (Chroma + chunks table)
                                              └─ fail → status=needs_review + review_queue (+ reasons)
Query → hybrid (dense ∪ BM25, RRF) → rerank → confidence gate → prompt (JSON) → LLM
      → parse → citation verification → answer → query log (+ feedback)
```

## 5. Milestones

1. **M1 Foundations**: package layout, config (env only), metadata schema + tests + docs, SQLite store, synthetic corpus generator (12 loan files, ~60 PDFs, 1 poor scan) + manifest with ground truth.
2. **M2 Ingestion**: loader, heading detection, tables, OCR interface + confidence gate + review queue, section-aware chunking, embeddings factory, Chroma/Weaviate repositories, ingestion CLI.
3. **M3 RAG core**: BM25, RRF hybrid, rerankers, LLM factory + offline extractive model, prompts, structured answer, no-answer handling, citation verification.
4. **M4 Use cases + logging + UI**: 6 use cases (clause lookup, RESPA map-reduce, appraisal vs sale price, balloon flagging table, classification, summary sheet MD/PDF), query logging w/ PII redaction + retention + feedback, Streamlit app (Ask, Use Cases, Ingest, Review Queue, Admin).
5. **M5 Evaluation & delivery**: golden set (30+), eval runner (RAGAS/offline, citation, no-answer, ablation), benchmarks, thresholds gate, Makefile, Dockerfile, docker-compose, CI workflow, README.

Each milestone: `ruff check`, `pytest`, then a commit.

## 6. Risks / open items

- Offline extractive model is a test double; real answer quality must be evaluated with a real provider (`EVAL_RAGAS_MODE=ragas`, `LLM_PROVIDER=openai`).
- Tesseract is installed in the Docker image; on hosts without it, image-only pages get confidence 0 and go to review (safe failure).
- Docker files could not be executed in the build environment (no Docker available); they are written to standard patterns.

## 7. Decisions made during implementation

- **Per-reranker score floor.** Reranker scores are normalised to [0,1] but their distributions differ, so
  `RETRIEVAL_MIN_SCORE` defaults per reranker (cohere 0.30, cross_encoder 0.40, lexical 0.60); setting the env
  var overrides it.
- **Reranker input carries context.** Passages are sent to the reranker as
  `Document: <file> (<type>) | Section: <title>` + text, so questions phrased by document ("in the title
  commitment") rank correctly.
- **Numbers via patterns over cited text.** Use cases 3-6 extract amounts/rates/dates with patterns over the
  retrieved chunk text (verifiable, exact), and fall back to the LLM only when no pattern matches.
- **Risk tier is rule-based** (`usecases/risk.py`) for auditability; mortgage type and status are LLM labels
  constrained to a fixed label set with a verified evidence quote.
- **Tables:** pdfplumber is kept as the extractor (PyMuPDF's `find_tables` was ~20x slower on the
  amortization tables in this environment); `TABLE_EXTRACTOR=none` skips table extraction.
- **Python 3.12+** (PEP 695 generics, `datetime.UTC`); Docker image uses 3.12.
- **Thresholds:** `eval/thresholds.yaml` has an `offline` profile (CI regression gate, just below observed
  values) and a `production` profile (targets for real-provider runs).
- **Gradio** not built (optional in the brief).

- **Uploads in any common format (post-M5).** Users could only add PDFs, and scans were unsearchable
  without Tesseract. Now: `ingestion/convert.py` turns .docx/.txt/.md/images into a PDF (keeping headings),
  the original stays beside it and citations name the original; `OCR_ENGINE=auto` falls back to bundled
  RapidOCR. The upload box is on the Ask page too.
- **Fixed document set is explicit.** Refusals keep the exact required sentence in `answer`; a separate
  `scope_note` says how many documents/loan files were searched and whether a named loan file is missing
  or still in review. Any workspace loan file id named in a question (not just `LF-####`) scopes the search.
- **Generated-upload benchmark (post-M5).** `synthetic/varied.py` writes loan documents in 4 layouts (US note,
  facility agreement, approval letter, term sheet) and 6 formats (PDF, Word, text, Markdown, scanned PDF,
  phone photo) with 20 known facts each plus distractors (superseded estimate rate, returned-payment fee);
  `evaluation/upload_bench.py` uploads each as its own loan file, asks every fact 2-4 ways plus questions
  whose answer is absent, and grades answers against the ground truth (value normalised: $/USD, 6.5%,
  four date styles; correct also needs a citation to that file). Seed 101 is the dev set used for tuning;
  seed 202 with different question wording is held out and was not tuned on. Decisions it drove:
  word-level RapidOCR with digit/date repair; per-engine OCR gate (RapidOCR 0.65/0.75) plus an
  "ink but no text" rule; a separate `RETRIEVAL_MIN_SCORE_SCOPED` (lexical 0.45, chosen by sweep so that
  correct refusals stay 100%) for questions limited to one uploaded file.

## 8. Status

All milestones M1-M5 complete: see README "Known limitations" for what was not verified in this environment.
