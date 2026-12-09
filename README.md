# Doctoray AI Summarizer

Two LangGraph-powered clinical summarization services that share the same PII masking, guardrails, and LLM (`Gemini -> Groq` via LangChain) pipeline and save results through your **Node.js backend APIs**:

1. **Appointment Video Summarizer** (`src.cli.main` / `src.cli.server`): fetches appointment video(s) from an HTTPS/S3 URL, extracts audio with `ffmpeg`, transcribes with **Deepgram -> Groq Whisper -> Sarvam Saaras AI** (LangChain `with_fallbacks`), saves the transcript, and generates a structured clinical summary.
2. **Document Summarizer** (`src.cli.document` / `src.cli.doc_server`): extracts text from **PDF, image, or text files** (local path, HTTPS/S3 URL, or backend ref), masks PII, runs guardrails, and generates & saves the same structured clinical summary.

```
Appointment:
  Backend / HTTPS / S3 video -> ffmpeg -> STT (Deepgram -> Groq -> Sarvam) -> save transcript
    -> INPUT guardrails (PII en+ar, injection, safety)
    -> LLM (Gemini -> Groq) -> OUTPUT guardrails (schema, groundedness, safety; 1 retry)
    -> save appointment summary

Document:
  Local file / HTTPS / S3 / Backend -> pypdf / Gemini OCR / text -> INPUT guardrails
    -> LLM (Gemini -> Groq) -> OUTPUT guardrails (1 retry)
    -> save document summary
```

**LangSmith** traces every run; a JSON result with latency and cost is printed/returned at the end.

---

## 1. Setup

Requirements: Python 3.12, `ffmpeg` on the PATH (`sudo apt install ffmpeg` or `brew install ffmpeg`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                # run every command from the repo root (the package is `src`)
python -m spacy download en_core_web_sm      # used by Presidio to find names (skip with PII_ENGINE=regex)
cp .env.example .env                         # then fill it in (section 3)
```

---

## 2. Running the Services (CLI & HTTP Server)

### A. Appointment Video Summarizer

**CLI:**
```bash
# Dry run (does everything except writing to the backend; writes local files to ./result/<id>/)
python -m src 12345 --dry-run --pretty

# Production run (saves transcript & summary to backend + local copy)
python -m src 12345
```

**HTTP Server (FastAPI):**
```bash
uvicorn src.cli.server:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` -> `{"status": "ok"}`
- `POST /summarize`
  ```bash
  curl -X POST http://localhost:8000/summarize \
    -H "Content-Type: application/json" \
    -H "x-api-key: $SUMMARIZER_API_KEY" \
    -d '{"appointment_id": "12345", "dry_run": false}'
  ```
  *(Omit `x-api-key` if `SUMMARIZER_API_KEY` is empty in `.env`. Concurrency is bounded by `MAX_CONCURRENT`, default `2`.)*

---

### B. Document Summarizer (PDF, Image, TXT)

**CLI:**
```bash
# Summarize a local PDF, image, or text file (dry run)
python -m src.cli.document ./report.pdf --dry-run --pretty
python -m src.cli.document ./prescription.png --dry-run --pretty

# Summarize with a specific document_id and remote HTTPS URL (or local path)
python -m src.cli.document D-101 --source https://cdn.example.com/lab-report.pdf --pretty

# Summarize by document_id (fetches file URL from BACKEND_DOCUMENTS_PATH)
python -m src.cli.document D-101
```

**HTTP Server (FastAPI, separate service):**
```bash
uvicorn src.cli.doc_server:app --host 0.0.0.0 --port 8001
```

Endpoints:
- `GET /health` -> `{"status": "ok"}`
- `POST /summarize-document`
  ```bash
  # Using a remote HTTPS URL or local file path
  curl -X POST http://localhost:8001/summarize-document \
    -H "Content-Type: application/json" \
    -H "x-api-key: $SUMMARIZER_API_KEY" \
    -d '{"document_id": "D-101", "source": "https://cdn.example.com/lab-report.pdf", "dry_run": false}'

  # Or fetching the document URL from your backend via BACKEND_DOCUMENTS_PATH
  curl -X POST http://localhost:8001/summarize-document \
    -H "Content-Type: application/json" \
    -H "x-api-key: $SUMMARIZER_API_KEY" \
    -d '{"document_id": "D-101", "dry_run": false}'
  ```
  `source` accepts a single path/URL string or a list of paths/URLs.

---

## 3. Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `BACKEND_BASE_URL`, `BACKEND_API_TOKEN` | Your Node.js API root and token. `BACKEND_AUTH_HEADER` / `BACKEND_AUTH_SCHEME` let you use e.g. `x-api-key` instead of `Authorization: Bearer`. |
| `BACKEND_VIDEOS_PATH`, `BACKEND_TRANSCRIPT_PATH`, `BACKEND_SUMMARY_PATH` | Appointment endpoints; `{appointment_id}` is substituted. |
| `BACKEND_DOCUMENTS_PATH`, `BACKEND_DOCUMENT_SUMMARY_PATH` | Document endpoints; `{document_id}` is substituted. |
| `BACKEND_TRANSCRIPT_METHOD`, `BACKEND_SUMMARY_METHOD`, `BACKEND_DOCUMENT_SUMMARY_METHOD` | `POST`, `PUT` or `PATCH`. |
| `AWS_REGION`, `S3_BUCKET` | S3 access (only needed for `s3://` or bare keys; plain `https://` URLs download directly without AWS). |
| `DEEPGRAM_API_KEY`, `DEEPGRAM_MODEL`, `STT_LANGUAGE` | Primary speech-to-text (`auto` detects language). |
| `GROQ_API_KEY`, `GROQ_MODEL` | First fallback STT (`whisper-large-v3-turbo`); also reused as Groq LLM key if `GROQ_LLM_API_KEY` is unset. |
| `SARVAM_API_KEY`, `SARVAM_MODEL`, `SARVAM_MODE` | Final fallback STT (`saaras:v4` / `saaras:v3` with diarization). |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `SUMMARY_LANGUAGE` | Primary summary LLM & document OCR/vision model. |
| `GROQ_LLM_API_KEY`, `GROQ_LLM_MODEL` | Fallback summary LLM (reuses `GROQ_API_KEY` if unset). |
| `PII_ENGINE`, `PII_LANGUAGES`, `PII_SCORE_THRESHOLD` | PII masking (`presidio` or `regex`; default `PII_LANGUAGES=en,ar`). |
| `MAX_CONCURRENT`, `SUMMARIZER_API_KEY` | HTTP server concurrency limit and optional `x-api-key` auth header. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Tracing (free tier). |
| `ON_OUTPUT_GUARDRAIL_FAILURE` | `skip` (default) or `save`, see section 6. |
| `*_PRICE_*` | Optional prices so the result shows cost (free tiers cost $0). |

Everything else is in `.env.example` with comments.

---

## 4. What Your Backend Must Provide

| Call | Assumed contract |
|---|---|
| `GET {BASE}{BACKEND_VIDEOS_PATH}` | Returns video location(s): `["https://..."]`, `["s3://bucket/key.mp4"]`, `["recordings/42/call.mp4"]` (needs `S3_BUCKET`), `[{"url": ...}]`, or wrapped in `{"data": ...}` / `{"videos": ...}`. |
| `PATCH/POST {BASE}{BACKEND_TRANSCRIPT_PATH}` | Body: `{ transcript, status (1=success, 2=failed), segments:[{start,end,speaker,text}], language, durationSeconds, provider, model, errorMessage?, error? }` |
| `PATCH/POST {BASE}{BACKEND_SUMMARY_PATH}` | Body: `{ summary (Markdown), summaryJson (structured or null on failure), status (1=success, 2=failed), metadata:{ generatedAt, model, guardrailsPassed, urgentFlags, aiGenerated }, errorMessage?, error? }` |
| `GET {BASE}{BACKEND_DOCUMENTS_PATH}` | Returns document file location(s) in the same shapes as videos. |
| `PATCH/POST {BASE}{BACKEND_DOCUMENT_SUMMARY_PATH}` | Same summary payload shape as appointment summary (`status=1` on success, `status=2` with `errorMessage` & `error` on failure). |

**If your endpoints expect other field names, edit `src/integrations/backend_api/payloads.py`**.

---

## 5. Run as a Background Job from Node.js

Copy `clients/node/summarizer.js` into your Node project (set `SUMMARIZER_DIR` to this folder) and call it when a call ends:

```js
const { summarizeAppointment } = require('./summarizer');
summarizeAppointment(appointmentId).then((r) => console.log(r.status, r.metrics?.cost_usd));
```

**Contract.** stdout is ONE JSON object; stderr is JSON-lines logs.

| Exit code | `status` | Meaning |
|---|---|---|
| 0 | `completed` | Transcript/document and summary saved |
| 1 | `failed` | Something broke; `retryable: true` for network/5xx/rate-limit problems, `false` for missing media/bad credentials |
| 2 | `blocked` | Input guardrails refused the text (reasons in `block_reasons`); raw transcript is still saved for appointments |
| 3 | `rejected` | Summary failed output guardrails and was not saved (details in `guardrail_issues`) |
| 4 | `config_error` | Missing configuration |

---

## 6. Guardrails

| Stage | Check | How | On failure |
|---|---|---|---|
| Input | PII | Regex (Aadhaar, PAN, phone, email, card) then Presidio + spaCy (`en,ar`) for names/entities. Runs first: only masked text goes to LLMs and LangSmith | Masked; counts in the result |
| Input | Prompt injection | Strict regex patterns plus an LLM screen | `blocked` (`INJECTION_ACTION=flag` to only record) |
| Input | Off-topic / unsafe / too short | Word minimum plus LLM screen (fails closed) | `blocked` |
| Output | Schema | Pydantic `ClinicalSummary` through LangChain structured output | One retry with the error, then `rejected` |
| Output | Groundedness | Every item carries a verbatim `evidence_quote`, fuzzy-matched against the source text; medication names must appear in source; optional LLM judge | One retry, then `rejected` |
| Output | Safety policy | Advice must come from the doctor; no unmasked identifiers in the summary | One retry, then `rejected` |

By default (`ON_OUTPUT_GUARDRAIL_FAILURE=skip`), a summary that still fails output guardrails after retry is **not** sent to your backend; the draft is kept in `result/<id>/summary_rejected.json` (exit code 3). Set `save` to store it flagged with `metadata.guardrailsPassed=false`.

---

## 7. Observability & Privacy

* **LangSmith**: one trace per run with spans per stage, STT calls, and LLM calls. Only PII-masked text enters traces.
* **Latency and cost**: the result has `metrics.stage_ms`, `total_ms`, token counts, and `cost_usd`.
* **Local copy** (`OUTPUT_DIR`, disable with `SAVE_LOCAL_COPY=false`): `transcript.json` / `document_text.json`, `summary.json`, `run_report.json` per ID.
* **Temp files**: downloaded videos/documents, audio, and raw temp files in `WORK_DIR` are deleted after every run.

---

## 8. Tests

```bash
pip install -r requirements-dev.txt && python -m pytest -q
lint-imports        # checks the module boundaries in .importlinter
```

---

## 9. Layout

```
src/
  cli/
    main.py          appointment CLI entrypoint (`python -m src <id>`)
    server.py        appointment FastAPI server (`uvicorn src.cli.server:app`)
    document.py      document CLI entrypoint (`python -m src.cli.document ...`)
    doc_server.py    document FastAPI server (`uvicorn src.cli.doc_server:app`)
  pipeline/
    nodes.py, graph.py, container.py, runner.py, state.py          appointment pipeline
    doc_nodes.py, doc_runner.py, doc_state.py                      document pipeline
    ports.py                                                       shared interfaces
  integrations/
    backend_api/     Node.js API client, payloads.py, ref parsing
    storage/         S3 / HTTP downloader, local output copy
    media/           ffmpeg
    document/        PDF (pypdf + Gemini OCR), image (Gemini Vision), and text extractor
    stt/             Deepgram -> Groq Whisper -> Sarvam Saaras AI (LangChain RunnableWithFallbacks)
    llm/             Gemini -> Groq LLM (LangChain RunnableWithFallbacks)
  guardrails/        input and output guardrails
  summarization/     ClinicalSummary schema, prompt, service, Markdown rendering
  transcription/     transcript models, provider interfaces, formatting
  privacy/           PII masking (regex + Presidio en/ar)
  core/              settings, errors, logging, metrics, LLM interface
clients/node/summarizer.js   Node.js wrapper
```

Dependencies only point downwards (`cli -> pipeline -> integrations -> guardrails -> summarization -> privacy | transcription -> core`), enforced by `lint-imports`.
