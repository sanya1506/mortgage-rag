# GenAI Document Q&A Chatbot — Mortgage RAG

Grounded question answering, summarisation and cross-document comparison over mortgage loan files
(loan agreements, RESPA disclosures, appraisal reports, title commitments) for loan officers and
compliance teams. Every answer cites **document + page + section**, every citation is verified after
generation, and the system refuses ("I couldn't find sufficient evidence in the uploaded documents.")
rather than answering from general knowledge.

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    A[PDFs] --> B[PyMuPDF text + font-based headings]
    B --> C[pdfplumber tables]
    B -->|page without text layer| D[OCR: RapidOCR bundled / Tesseract / Textract]
    C --> E[Clean & normalise]
    D --> E
    E --> F{OCR quality gate<br/>OCR_MIN_PAGE_CONF / OCR_MIN_DOC_CONF}
    F -->|below threshold| RQ[(Review queue<br/>status=needs_review)]
    RQ -->|approve| G
    F -->|pass| G[Section-aware chunking<br/>headings → RecursiveCharacterTextSplitter]
    G --> V[Validate ChunkMetadata]
    V --> H[Embeddings<br/>ada-002 / BGE-large]
    H --> VDB[(ChromaDB / Weaviate)]
    V --> SQL[(SQLite: documents, chunks,<br/>review queue, queries, feedback)]
  end
  subgraph Query
    Q[Question] --> R1[Dense search]
    Q --> R2[BM25 search]
    R1 --> RRF[Reciprocal rank fusion]
    R2 --> RRF
    RRF --> RR[Rerank<br/>Cohere / cross-encoder]
    RR --> CG{max score ≥<br/>RETRIEVAL_MIN_SCORE?}
    CG -->|no| NA[Refusal, no LLM call]
    CG -->|yes| LLM[LLM JSON answer + citations<br/>GPT-4 Turbo / LLaMA 3 / Gemini Pro]
    LLM --> CV[Citation verification<br/>retrieved? quote match? entailed?]
    CV --> ANS[Answer + verified citations]
    ANS --> LOG[(Query log, PII hashed)]
    NA --> LOG
  end
  VDB --> R1
  SQL --> R2
  ANS --> UI[Streamlit: Ask · Use cases · Ingest · Review queue · Admin]
```

## Quick start

### Docker (recommended)

```bash
cp .env.example .env          # add OPENAI_API_KEY and COHERE_API_KEY (default profile)
docker compose up --build     # http://localhost:8501 ; the sample corpus is indexed on first start
```

Fully local (no data leaves the host): set `LLM_PROVIDER=ollama`, `EMBEDDING_PROVIDER=bge`,
`RERANKER=cross_encoder`, build with `--build-arg EXTRAS="ollama,ocr,ui,local-models"`, then
`docker compose --profile local up` and `docker compose exec ollama ollama pull llama3`.
Weaviate instead of Chroma: `VECTOR_DB=weaviate` and `docker compose --profile weaviate up`.

### Adding your own documents

Use **Add your own documents** on the Ask page (or the Ingest page), or the CLI
(`python -m mortgage_rag.cli ingest path/to/folder --loan-file-id MY-DOCS`). Accepted: PDF, Word (.docx), text,
Markdown and images; scans and photos are OCR'd. Each upload reports whether it became searchable; pages
whose OCR confidence is too low go to the Review Queue instead. The assistant only answers from documents in
its index: when it refuses, it says how many documents it searched and, if the question names a loan file
that is missing or still in review, says so.

### Local, no API keys (offline profile)

Windows, one command (indexes the sample corpus on first run, then opens http://localhost:8501):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_app_offline.ps1
```

Or step by step:

```bash
pip install -e ".[dev,ui]"
export LLM_PROVIDER=extractive EMBEDDING_PROVIDER=hash RERANKER=lexical OCR_ENGINE=none
python -m mortgage_rag.cli ingest data/corpus
python -m mortgage_rag.cli ask "What is the prepayment penalty clause in the loan agreement for LF-1002?"
streamlit run app/Home.py
make test          # pytest + coverage gate (80%)
make eval-offline  # writes eval/report.md, eval/report.json, eval/benchmarks.md; fails below eval/thresholds.yaml
```

The offline profile swaps in deterministic test doubles (hash embeddings, lexical reranker, an extractive
"LLM" that honours the same prompt/JSON contract). It exists so CI can exercise the *whole* pipeline without
keys; it is not a production model.

### CLI

| Command | What it does |
|---|---|
| `cli generate-corpus` | Regenerate the synthetic corpus + `manifest.json` (ground truth with gold pages) |
| `cli ingest PATH [--loan-file-id X] [--reindex]` | Ingest a PDF or folder (folder name = loan file id) |
| `cli ask "question" [--loan-file LF-1002] [--json]` | Grounded Q&A |
| `cli review list / approve --id N / reject --id N` | OCR review queue |
| `cli usecase respa\|compare\|balloon\|classify\|sheet [--loan-file X] [--out f.md/.csv/.pdf]` | Use cases |
| `cli purge-logs [--days N]` | Enforce log retention |

(`python -m mortgage_rag.cli ...`)

## Use cases

| # | Use case | Implementation |
|---|---|---|
| 1 | "What is the prepayment penalty clause in this loan agreement?" | `usecases/clause.py` — scoped hybrid retrieval + grounded answer |
| 2 | "Summarize all RESPA disclosures across 50 loan files" | `usecases/respa_summary.py` — map (per loan file, parallel) → reduce |
| 3 | "Compare appraisal value vs. sale price" | `usecases/compare.py` — cited field extraction from appraisal + loan agreement, gap finding, cross-source consistency check |
| 4 | "Flag all loans with balloon payment provisions" | `usecases/balloon.py` — per-file retrieval + LLM classification + verified quote → table (Markdown/CSV) |
| 5 | Batch classification: mortgage type, loan status, risk tier | `usecases/classify.py` — LLM labels constrained to a label set with verified evidence; risk tier by explainable rules (`usecases/risk.py`) |
| 6 | Loan summary sheet | `usecases/summary_sheet.py` — every value cited; export Markdown + PDF |

All six are in the Streamlit **Use cases** page and tested against the corpus ground truth (`tests/test_usecases.py`).

## Design decisions

- **Metadata first.** `ChunkMetadata` (`mortgage_rag/schemas/metadata.py`, documented in
  [docs/metadata.md](docs/metadata.md)) is validated on write; invalid chunks fail the document instead of
  being indexed. Chunk ids are deterministic (`{document_id}:{page}:{chunk_index}`); chunks never cross
  pages, so each citation maps to exactly one page.
- **Section-aware chunking.** Headings are detected from font weight/size plus numbered / ALL-CAPS patterns;
  pages are cut at headings first, then split by paragraph → line → sentence. The section title is carried
  across page breaks and prepended to the text used for embedding/BM25.
- **Hybrid retrieval + rerank.** Dense and BM25 lists are fused with RRF (k=60) and reranked. Reranker scores
  are normalised to [0,1]; `RETRIEVAL_MIN_SCORE` defaults per reranker (Cohere 0.30, cross-encoder 0.40,
  lexical 0.60) and can be overridden.
- **Refuse, don't guess.** Three layers: the confidence gate skips the LLM; the system prompt mandates the
  exact refusal; and if citation verification strips every citation, the answer becomes a refusal.
- **Citations are verified, not trusted.** (a) chunk was retrieved, (b) quote fuzzy-matches the chunk
  (rapidfuzz ≥ 85), (c) the chunk entails the claim (LLM-as-judge by default; NLI or lexical selectable).
  File/page/section always come from the chunk store, never from the LLM. `CITATION_POLICY=strip|flag`.
- **Numbers come from text, not from generation.** Use cases 3–6 extract amounts/rates with patterns over the
  retrieved, cited chunk text, falling back to the LLM only when no pattern matches.
- **Defaults.** GPT-4 Turbo (reliable JSON output) with ada-002 and Cohere Rerank; the fully-local profile is
  one env change away. The embedding model is stored per chunk and the vector collection is namespaced by it.
- **Privacy.** Logs hash (or redact) SSNs, account/loan numbers, e-mails, phones, and borrower names harvested
  at ingestion; no chunk text or quotes in logs unless `LOG_INCLUDE_CHUNK_TEXT=true`; retention purge on start
  and via CLI/Admin page. All configuration is via environment variables; `.env` is git-ignored.

## Evaluation

`eval/golden.jsonl` (34 questions: answerable, multi-document, unanswerable — each with gold file/page) is built
from the corpus manifest. `make eval` reports RAGAS metrics (faithfulness, answer relevancy, context precision,
context recall), citation precision/recall and page accuracy, no-answer precision/recall, hit-rate@k for
dense / BM25 / hybrid / hybrid+rerank, and benchmarks (pages/min, p50/p95 latency, index size). CI fails if
any metric is below `eval/thresholds.yaml`. See [eval/report.md](eval/report.md) and
[eval/benchmarks.md](eval/benchmarks.md).

`EVAL_RAGAS_MODE=ragas` (with `pip install .[eval]` and an LLM key) uses the ragas library; the default
`offline` mode computes deterministic lexical re-implementations of the same four metrics and labels them so.

### Upload benchmark (generated documents, checked fact by fact)

`make upload-bench` generates 24 loan documents in 4 layouts and 6 formats (PDF, Word, text, Markdown,
scanned PDF, phone photo), uploads each as its own loan file, asks about each of 20 known facts in 2-4
wordings plus questions whose answer is not in the document, and grades every answer against the generated
ground truth (correct = the true value is in the answer and the citation is the uploaded file). Results with
the offline profile (`LLM_PROVIDER=extractive`, no API key):

| Set | Questions | Correct | Wrong | Refused (answerable) | Correct refusals (answer absent) | Facts readable after extraction/OCR |
|---|---|---|---|---|---|---|
| Dev, seed 101 (tuned on) | 1,224 | 69.1% | 8.2% | 22.7% | 100% | 98.9% |
| Held out, seed 202, unseen wording | 1,056 | 44.0% | 4.3% | 51.8% | 100% | 99.0% |

The held-out set is the honest number for the offline engine: it matches words, so questions worded unlike
the document are refused (it does not invent answers: 100% correct refusals on both sets). Text formats score
about 79%, scans 53% and photos 46% on the dev set. Reports with per-fact, per-layout and per-format tables and
every failed case: [eval/upload_bench/](eval/upload_bench/). `--calibrate` disables the confidence gate and
prints the threshold sweep used to pick `RETRIEVAL_MIN_SCORE_SCOPED`.

## Repository layout

```
mortgage_rag/
  schemas/        metadata.py (chunk contract), answers.py (LLM + API models)
  ingestion/      loader, cleaning, ocr, quality_gate, chunking, doctype, pipeline
  vectorstore/    base (repository protocol), chroma_repo, weaviate_repo
  retrieval/      bm25, hybrid (RRF), rerank, text
  llm/            factory (OpenAI/Ollama/Gemini/offline), prompts (versioned), extractive (CI double)
  generation/     structured (JSON + repair), citations (verification)
  observability/  pii, query_log, logs
  usecases/       clause, respa_summary, compare, balloon, classify, risk, fields, summary_sheet
  evaluation/     golden, metrics, runner, ragas_adapter
  synthetic/      corpus generator + PDF writer
  service.py      RAGService (ask / retrieve / feedback)
  cli.py
app/              Streamlit: Home (Ask), Use Cases, Ingest, Review Queue, Admin
data/corpus/      synthetic sample corpus (12 loan files, 49 PDFs, 1 deliberately poor scan)
eval/             golden set, thresholds, reports
```

## Known limitations

- **Quality numbers in this repo come from the offline profile.** The checked-in report measures the
  pipeline (retrieval, gating, verification, logging) with deterministic stand-ins; real answer quality must
  be measured with `LLM_PROVIDER=openai` (or ollama/gemini) and `EVAL_RAGAS_MODE=ragas`. Provider adapters
  for OpenAI, Ollama, Gemini, Cohere, BGE and the cross-encoder are written against their LangChain/SDK
  interfaces but were not exercised against live services in this build environment.
- **Synthetic corpus.** Documents are short (1–7 pages) and regular; real 500-page loan files have scanned
  exhibits, handwriting, inconsistent headings, and multi-column layouts that heading detection will handle
  less well.
- **OCR.** RapidOCR (ONNX, pip-installed, no system binary) is bundled and picked by `OCR_ENGINE=auto`
  when Tesseract is absent; it handles clean scans and phone photos but not handwriting or very degraded
  scans (the sample poor scan still goes to review, by design). Without any OCR engine, image-only pages get
  confidence 0 and go to the review queue (a safe failure). An approved low-confidence document is indexed
  with its OCR confidence in metadata, but answers are not further down-weighted.
- **Offline answer engine.** Without an API key the app answers with `LLM_PROVIDER=extractive`: it quotes the
  best-matching sentences (IDF-weighted, mortgage synonyms, prefers sentences stating a value). It cannot
  compute or compare ("difference between X and Y" returns the facts, or a refusal) and is weaker on
  open-ended questions; set `LLM_PROVIDER=openai|gemini|ollama` for generated answers.
- **Formats.** PDF, Word (.docx), text/Markdown and images (PNG/JPG/TIFF/BMP) are accepted; non-PDF files
  are converted to a PDF so they get page numbers, previews and the same pipeline. Legacy .doc, Excel and
  e-mail files are rejected with a clear message. Word page numbers are those of the generated PDF, not of
  Word's own layout.
- **Docker/CI not executed here.** The Dockerfile, compose file and GitHub Actions workflow follow standard
  patterns but Docker was not available in the build environment.
- **Scale.** BM25 is an in-memory index rebuilt when the corpus changes and SQLite is single-node — fine for
  thousands of documents, not for millions; swap in OpenSearch/Postgres behind the same interfaces.
- **PII name redaction** relies on names harvested from known document patterns plus honorifics; names that
  appear only in free text of a question may slip through (SSNs/account numbers are pattern-based and robust).
- **Ingestion speed** is dominated by pdfplumber table extraction; `TABLE_EXTRACTOR=none` skips it.
- Gradio (optional in the brief) was not built.
