FROM python:3.12-slim

ARG APP_UID=1106
ARG APP_GID=1106

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WORK_DIR=/app/work \
    OUTPUT_DIR=/app/result \
    SAVE_LOCAL_COPY=true

WORKDIR /app

# ffmpeg is required to extract audio from appointment recordings
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && python -m spacy download en_core_web_sm

COPY src/ ./src/

RUN addgroup --system --gid "${APP_GID}" appgroup \
    && adduser --system --uid "${APP_UID}" --ingroup appgroup appuser \
    && mkdir -p /app/work /app/result \
    && chown -R appuser:appgroup /app \
    && chmod 1777 /app/work /app/result

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Serves both POST /summarize (appointments) and POST /summarize-document (PDF/image/txt).
# For a standalone document-only server, override CMD with: ["uvicorn", "src.cli.doc_server:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["uvicorn", "src.cli.server:app", "--host", "0.0.0.0", "--port", "8000"]
