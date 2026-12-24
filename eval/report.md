# Evaluation report

Generated 2026-12-24T06:54:15+00:00 - profile `offline` - LLM `extractive:extractive-v1` - embeddings `hash-384-v1` - reranker `lexical` - 34 golden questions.

**Threshold gate: PASS**

## Answer quality

| Metric | Value |
|---|---|
| Answer accuracy (gold facts present) | 0.923 |
| Answered rate (answerable questions) | 1.000 |

## RAGAS metrics (mode: `offline`)

| Metric | Value |
|---|---|
| faithfulness | 1.000 |
| answer_relevancy | 0.756 |
| context_precision | 0.942 |
| context_recall | 1.000 |

> `offline` mode re-implements the four RAGAS metrics with deterministic lexical judgements so CI can run without API keys. Run with `EVAL_RAGAS_MODE=ragas` and a real LLM for the library implementation.

## Citation accuracy (tracked separately from RAGAS)

| Metric | Value |
|---|---|
| citation_precision | 1.000 |
| citation_recall | 0.962 |
| page_accuracy | 1.000 |
| citations_returned | 30 |

## No-answer handling

| Metric | Value |
|---|---|
| precision | 1.000 |
| recall | 0.875 |
| f1 | 0.933 |
| tp | 7 |
| fp | 0 |
| fn | 1 |

## Retrieval ablation (hit-rate, k=5)

| Configuration | hit@5 | hit@1 |
|---|---|---|
| dense_only | 1.000 | 0.962 |
| sparse_only | 1.000 | 1.000 |
| hybrid_rrf | 1.000 | 1.000 |
| hybrid_rrf_rerank | 1.000 | 1.000 |

## By question type

| Type | n | accuracy |
|---|---|---|
| answerable | 20 | 1.000 |
| multi_doc | 6 | 0.667 |
| unanswerable | 8 | n/a |

## Per-question results

| id | type | refused | correct | citations | gold |
|---|---|---|---|---|---|
| g001 | answerable | False | 1.000 | LF-1002_loan_agreement.pdf p.2 | LF-1002_loan_agreement.pdf p.2 |
| g002 | answerable | False | 1.000 | LF-1005_loan_agreement.pdf p.2 | LF-1005_loan_agreement.pdf p.2 |
| g003 | answerable | False | 1.000 | LF-1001_loan_agreement.pdf p.2 | LF-1001_loan_agreement.pdf p.2 |
| g004 | answerable | False | 1.000 | LF-1003_loan_agreement.pdf p.2 | LF-1003_loan_agreement.pdf p.2 |
| g005 | answerable | False | 1.000 | LF-1006_loan_agreement.pdf p.2 | LF-1006_loan_agreement.pdf p.2 |
| g006 | answerable | False | 1.000 | LF-1012_loan_agreement.pdf p.2 | LF-1012_loan_agreement.pdf p.2 |
| g007 | answerable | False | 1.000 | LF-1004_loan_agreement.pdf p.2 | LF-1004_loan_agreement.pdf p.2 |
| g008 | answerable | False | 1.000 | LF-1008_loan_agreement.pdf p.2 | LF-1008_loan_agreement.pdf p.2 |
| g009 | answerable | False | 1.000 | LF-1004_appraisal_report.pdf p.1 | LF-1004_appraisal_report.pdf p.1 |
| g010 | answerable | False | 1.000 | LF-1009_appraisal_report.pdf p.1 | LF-1009_appraisal_report.pdf p.1 |
| g011 | answerable | False | 1.000 | LF-1003_loan_agreement.pdf p.1 | LF-1003_loan_agreement.pdf p.1 |
| g012 | answerable | False | 1.000 | LF-1011_loan_agreement.pdf p.1 | LF-1011_loan_agreement.pdf p.1 |
| g013 | answerable | False | 1.000 | LF-1004_respa_disclosures.pdf p.1 | LF-1004_respa_disclosures.pdf p.1 |
| g014 | answerable | False | 1.000 | LF-1005_respa_disclosures.pdf p.1 | LF-1005_respa_disclosures.pdf p.1 |
| g015 | answerable | False | 1.000 | LF-1007_title_commitment.pdf p.1 | LF-1007_title_commitment.pdf p.1 |
| g016 | answerable | False | 1.000 | LF-1010_title_commitment.pdf p.1 | LF-1010_title_commitment.pdf p.1 |
| g017 | answerable | False | 1.000 | LF-1002_respa_disclosures.pdf p.1 | LF-1002_respa_disclosures.pdf p.1 |
| g018 | answerable | False | 1.000 | LF-1008_respa_disclosures.pdf p.1 | LF-1008_respa_disclosures.pdf p.1 |
| g019 | answerable | False | 1.000 | LF-1006_loan_agreement.pdf p.1 | LF-1006_loan_agreement.pdf p.1 |
| g020 | answerable | False | 1.000 | LF-1012_loan_agreement.pdf p.1 | LF-1012_loan_agreement.pdf p.1 |
| g021 | multi_doc | False | 0.000 | LF-1001_loan_agreement.pdf p.2 | LF-1001_appraisal_report.pdf p.1; LF-1001_loan_agreement.pdf p.2 |
| g022 | multi_doc | False | 0.000 | LF-1010_loan_agreement.pdf p.2 | LF-1010_appraisal_report.pdf p.1; LF-1010_loan_agreement.pdf p.2 |
| g023 | multi_doc | False | 1.000 | LF-1003_loan_agreement.pdf p.2; LF-1003_respa_disclosures.pdf p.1 | LF-1003_respa_disclosures.pdf p.1; LF-1003_loan_agreement.pdf p.2 |
| g024 | multi_doc | False | 1.000 | LF-1011_loan_agreement.pdf p.2; LF-1011_respa_disclosures.pdf p.1 | LF-1011_respa_disclosures.pdf p.1; LF-1011_loan_agreement.pdf p.2 |
| g025 | multi_doc | False | 1.000 | LF-1005_title_commitment.pdf p.1; LF-1005_loan_agreement.pdf p.1 | LF-1005_loan_agreement.pdf p.1; LF-1005_title_commitment.pdf p.1 |
| g026 | multi_doc | False | 1.000 | LF-1009_title_commitment.pdf p.1; LF-1009_loan_agreement.pdf p.1 | LF-1009_loan_agreement.pdf p.1; LF-1009_title_commitment.pdf p.1 |
| g027 | unanswerable | True | n/a | - | - |
| g028 | unanswerable | True | n/a | - | - |
| g029 | unanswerable | True | n/a | - | - |
| g030 | unanswerable | True | n/a | - | - |
| g031 | unanswerable | True | n/a | - | - |
| g032 | unanswerable | True | n/a | - | - |
| g033 | unanswerable | False | n/a | LF-1004_respa_disclosures.pdf p.1; LF-1004_loan_agreement.pdf p.2 | - |
| g034 | unanswerable | True | n/a | - | - |
