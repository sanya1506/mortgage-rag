# Start the Streamlit app with the key-free offline profile.
# Builds the index from the sample corpus on first run (about 1-2 minutes), then opens the app.
#   powershell -ExecutionPolicy Bypass -File scripts\run_app_offline.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$env:LLM_PROVIDER = "extractive"
$env:EMBEDDING_PROVIDER = "hash"
$env:RERANKER = "lexical"
$env:OCR_ENGINE = "auto"
$env:CITATION_ENTAILMENT = "llm"
if (-not $env:DATA_DIR) { $env:DATA_DIR = "data/index" }
if (-not $env:LOG_DIR) { $env:LOG_DIR = "data/logs" }

if (-not (Test-Path (Join-Path $env:DATA_DIR "rag.db"))) {
    Write-Host "No index in $env:DATA_DIR yet - ingesting the sample corpus (one-time, ~1-2 min)..."
    python -m mortgage_rag.cli ingest data/corpus
    if ($LASTEXITCODE -ne 0) { throw "ingestion failed" }
}

python -m streamlit run app/Home.py --server.port 8501 --browser.gatherUsageStats false
