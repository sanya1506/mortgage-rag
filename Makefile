PY ?= python
OFFLINE = LLM_PROVIDER=extractive EMBEDDING_PROVIDER=hash RERANKER=lexical OCR_ENGINE=none CITATION_ENTAILMENT=llm

.PHONY: install lint format test corpus golden ingest app eval eval-offline upload-bench docker-up

install:
	$(PY) -m pip install -e ".[dev,ui]"

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix . && $(PY) -m ruff format .

test:
	$(PY) -m pytest --cov=mortgage_rag --cov-report=term --cov-fail-under=80

corpus:
	$(PY) -m mortgage_rag.cli generate-corpus --out data/corpus

golden:
	$(PY) -m mortgage_rag.evaluation.golden --corpus data/corpus --out eval/golden.jsonl

ingest:
	$(PY) -m mortgage_rag.cli ingest data/corpus

app:
	streamlit run app/Home.py

# Uses whatever providers the environment configures (production profile when real keys are set).
eval:
	DATA_DIR=data/eval_index LOG_DIR=data/logs/eval $(PY) -m mortgage_rag.evaluation.runner

# Deterministic, key-free evaluation used by CI.
eval-offline:
	$(OFFLINE) DATA_DIR=data/eval_index LOG_DIR=data/logs/eval $(PY) -m mortgage_rag.evaluation.runner

# Generated-upload benchmark: 24 varied documents (6 formats incl. scans/photos), every fact checked against
# ground truth. Dev seed 101 (used for tuning) and held-out seed 202 with unseen question wording.
upload-bench:
	$(OFFLINE) OCR_ENGINE=auto DATA_DIR=data/bench LOG_DIR=data/logs/bench $(PY) -m mortgage_rag.evaluation.upload_bench --seed 101 --base-index data/eval_index --out eval/upload_bench
	$(OFFLINE) OCR_ENGINE=auto DATA_DIR=data/bench LOG_DIR=data/logs/bench $(PY) -m mortgage_rag.evaluation.upload_bench --seed 202 --holdout --base-index data/eval_index --out eval/upload_bench

docker-up:
	docker compose up --build
