# Chunk metadata schema (v1.0)

Defined in [`mortgage_rag/schemas/metadata.py`](../mortgage_rag/schemas/metadata.py) as the Pydantic
model `ChunkMetadata`. It is the **single contract** shared by ingestion (written with every chunk),
retrieval (filters), citations (page/section shown to users) and query logs (chunk ids, never text).

| Field | Type | Rules |
|---|---|---|
| `document_id` | UUID | Generated per document at ingestion. |
| `loan_file_id` | str (1–64) | Folder name of the loan file (e.g. `LF-1004`) or explicit `--loan-file-id`. |
| `filename` | str (1–255) | Original file name. |
| `document_type` | enum | `loan_agreement` \| `respa` \| `appraisal` \| `title_insurance` \| `other`. |
| `upload_timestamp` | datetime | Must be timezone-aware; stored as UTC. |
| `chunk_id` | str | Deterministic: `{document_id}:{page_number}:{chunk_index}`. Validated to equal that value. |
| `chunk_index` | int ≥ 0 | Position of the chunk **within its page**. |
| `page_number` | int ≥ 1 | 1-based PDF page. Chunks never span pages, so a citation always has exactly one page. |
| `section_title` | str \| null | Nearest heading detected on or before this chunk (carried across pages). Whitespace-normalised. |
| `char_start` / `char_end` | int | Offsets in the cleaned page text; `char_end > char_start`. |
| `source_type` | enum | `native_text` \| `ocr`. |
| `ocr_confidence` | float [0,1] \| null | Required for `ocr`, must be null for `native_text`. |
| `embedding_model` | str | Exact embedding model name; the vector collection is also namespaced by it. |
| `schema_version` | str | Must equal `1.0` for this code version. |

## Validation on write

`ChunkMetadata.validate_strict()` raises `MetadataValidationError`. The ingestion pipeline validates
every chunk before writing to SQLite or the vector DB; a single invalid chunk aborts indexing of that
document (status `failed`, reason logged) so partial documents are never searchable. Extra fields are
forbidden (`extra="forbid"`).

## Vector DB representation

Chroma accepts only flat primitive metadata, so `to_flat_dict()` drops nulls and serialises UUID /
datetime / enums to strings; `from_flat_dict()` re-validates when reading back.

## Versioning

Changing a field's meaning or adding a required field bumps `SCHEMA_VERSION`; re-index the corpus
(`python -m mortgage_rag.cli ingest --reindex`). Older chunks then fail validation instead of being
silently mixed in.
