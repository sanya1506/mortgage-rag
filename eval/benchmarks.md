# Performance benchmarks

Generated 2026-12-14T14:44:03+00:00 on `Windows-11-10.0.26300-SP0` (Python 3.14.6), profile `offline`.

## Ingestion

| Metric | Value |
|---|---|
| Documents | 49 (48 indexed, 1 sent to review) |
| Pages | 121 |
| Chunks | 533 |
| Wall time | 71.72 s |
| **Throughput** | **101.200 pages/min** |

## Query latency (end-to-end `ask`, golden set)

| Metric | ms |
|---|---|
| p50 | 42.570 |
| p95 | 90.970 |
| mean | 67.628 |

## Index size

| Component | Size |
|---|---|
| ChromaDB (vectors) | 3.31 MiB |
| SQLite (chunks, docs, logs) | 0.86 MiB |

Notes: the offline profile uses hash embeddings, the lexical reranker and the extractive model, so latency excludes network/LLM time. With GPT-4 Turbo + Cohere Rerank expect generation to dominate (seconds). Ingestion time is dominated by pdfplumber table extraction on amortization-schedule pages.
