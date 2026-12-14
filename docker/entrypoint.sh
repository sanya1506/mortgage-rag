#!/bin/sh
set -e
# Optionally index the bundled synthetic corpus on first start (idempotent: unchanged files are skipped).
if [ "${INGEST_SAMPLE_CORPUS:-true}" = "true" ]; then
  python -m mortgage_rag.cli ingest data/corpus || echo "sample ingestion failed (check provider keys)"
fi
exec streamlit run app/Home.py --server.address=0.0.0.0 --server.port=8501 --browser.gatherUsageStats=false
