FROM python:3.12-slim

# Tesseract for the OCR fallback; libgl not needed (PyMuPDF wheels are self-contained).
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ARG EXTRAS="openai,ollama,gemini,cohere,ocr,ui"
COPY pyproject.toml README.md ./
COPY mortgage_rag ./mortgage_rag
RUN pip install --no-cache-dir ".[${EXTRAS}]"
COPY app ./app
COPY eval ./eval
COPY data/corpus ./data/corpus
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && useradd -m rag && chown -R rag /app
USER rag

ENV PYTHONUNBUFFERED=1 DATA_DIR=/app/data/index LOG_DIR=/app/data/logs
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
ENTRYPOINT ["/entrypoint.sh"]
