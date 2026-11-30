# Appointment summarizer (Doctoray AI)

A small Python job that turns a doctor-patient **video call** into a **transcript** and a **summary**, and saves both
through your **existing Node.js backend APIs**. No database, no queue, no web server: one command, one appointment id.

```
python -m src <appointment_id>
```

```
Node backend API -> video path(s) -> download from S3 -> ffmpeg (video to mono 16 kHz audio)
   -> Deepgram Nova (transcript, speaker labels) -> save transcript (backend API + local file)
   -> INPUT guardrails: PII masking, prompt injection, off-topic / unsafe
   -> Gemini via LangChain (structured summary)
   -> OUTPUT guardrails: Pydantic schema, safety policy, groundedness (one automatic retry)
   -> save summary (backend API + local file)
```

The pipeline is a **LangGraph** graph; **LangSmith** traces every run; a JSON result with latency and cost is printed at the end.

## 1. Setup

Requirements: Python 3.12, `ffmpeg` on the PATH (`sudo apt install ffmpeg` or `brew install ffmpeg`).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                # run every command from the repo root (the package is `src`)
python -m spacy download en_core_web_sm      # used by Presidio to find names (skip with PII_ENGINE=regex)
cp .env.example .env                         # then fill it in (section 2)
```

Try it without writing anything to your backend:

```bash
python -m src 12345 --dry-run --pretty
```

Then for real: `python -m src 12345`. Results land in `./output/12345/` too (section 6).

## 2. Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `BACKEND_BASE_URL`, `BACKEND_API_TOKEN` | Your Node.js API root and token. `BACKEND_AUTH_HEADER` / `BACKEND_AUTH_SCHEME` let you use e.g. `x-api-key` instead of `Authorization: Bearer`. |
| `BACKEND_VIDEOS_PATH`, `BACKEND_TRANSCRIPT_PATH`, `BACKEND_SUMMARY_PATH` | Endpoint paths; `{appointment_id}` is substituted. |
| `BACKEND_TRANSCRIPT_METHOD`, `BACKEND_SUMMARY_METHOD` | `POST`, `PUT` or `PATCH`. |
| `AWS_REGION`, `S3_BUCKET` | S3 access. Credentials use the normal AWS chain (env vars, profile, IAM role). `S3_BUCKET` is only needed when the API returns bare keys. |
| `DEEPGRAM_API_KEY`, `DEEPGRAM_MODEL`, `STT_LANGUAGE` | Speech-to-text. `auto` detects the language. |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `SUMMARY_LANGUAGE` | Summary model. |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Tracing (free tier). |
| `ON_OUTPUT_GUARDRAIL_FAILURE` | `skip` (default) or `save`, see section 5. |
| `*_PRICE_*` | Optional prices so the result shows cost (free tiers cost $0). |

Everything else is in `.env.example` with comments.

## 3. What your backend must provide (assumptions, adjust if different)

| Call | Assumed contract |
|---|---|
| `GET {BASE}/appointments/{id}/videos` | Returns the video location(s). Any of these shapes works: `["s3://bucket/key.mp4"]`, `["https://presigned-url"]`, `["recordings/42/call.mp4"]` (needs `S3_BUCKET`), `[{"url": ...}]`, `[{"path": ...}]`, `[{"key": ...}]`, or any of them wrapped in `{"data": ...}` / `{"videos": ...}`. Several videos are joined in order (by `createdAt` if present). |
| `POST {BASE}/appointments/{id}/transcript` | Body: `{ transcript, segments:[{start,end,speaker,text}], language, durationSeconds, provider, model }` |
| `POST {BASE}/appointments/{id}/summary` | Body: `{ summary (Markdown text), summaryJson (structured), metadata:{ generatedAt, model, guardrailsPassed, urgentFlags, aiGenerated } }` |

**If your endpoints expect other field names, edit `src/integrations/backend_api/payloads.py`** (one small file). Unsigned S3 URLs are
fetched with your AWS credentials; pre-signed URLs are fetched over plain HTTP. The backend token is never sent to S3.

## 4. Run it as a background job from Node.js

Copy `clients/node/summarizer.js` into your Node project (set `SUMMARIZER_DIR` to this folder) and call it when a call ends:

```js
const { summarizeAppointment } = require('./summarizer');
summarizeAppointment(appointmentId).then((r) => console.log(r.status, r.metrics?.cost_usd));
```

It spawns the Python process, limits concurrency (2), retries transient failures with back-off, and parses the result.
Any queue/cron works the same way. Please make sure the same appointment is not processed twice at the same time,
and use `BACKEND_SUMMARY_METHOD=PUT` if your summary endpoint is an upsert (re-runs then replace the old summary).

**Contract.** stdout is ONE JSON object; stderr is JSON-lines logs.

| Exit code | `status` | Meaning |
|---|---|---|
| 0 | `completed` | Transcript and summary saved |
| 1 | `failed` | Something broke; `retryable: true` for network/5xx/rate-limit problems, `false` for no video, no audio, bad credentials, no speech |
| 2 | `blocked` | Input guardrails refused the transcript (reasons in `block_reasons`); the transcript is still saved |
| 3 | `rejected` | Summary failed output guardrails and was not saved (details in `guardrail_issues`) |
| 4 | `config_error` | Missing configuration |

## 5. Guardrails

| Stage | Check | How | On failure |
|---|---|---|---|
| Input | PII | Regex (Aadhaar, PAN, phone, email, card) then Presidio + spaCy for names. Runs first: only masked text goes to Gemini and LangSmith | Masked; counts in the result |
| Input | Prompt injection | Strict regex patterns plus a Gemini screen | `blocked` (`INJECTION_ACTION=flag` to only record) |
| Input | Off-topic / unsafe / too short | Word minimum plus Gemini screen (fails closed) | `blocked` |
| Output | Schema | Pydantic `ClinicalSummary` through LangChain structured output | One retry with the error, then `rejected` |
| Output | Groundedness | Every item carries a verbatim `evidence_quote`, fuzzy-matched against the transcript; medication names must have been spoken; numbers not in the transcript are warned; optional LLM judge | One retry, then `rejected` |
| Output | Safety policy | Advice must come from the doctor; no unmasked identifiers in the summary | One retry, then `rejected` |

**No clinician review (your decision):** nobody checks the summary before it is stored. So by default
(`ON_OUTPUT_GUARDRAIL_FAILURE=skip`) a summary that still fails the output guardrails after the retry is **not** sent to your backend;
the draft is kept in `output/<id>/summary_rejected.json` and the exit code is 3. Set `save` to store it anyway, flagged with
`metadata.guardrailsPassed=false`. Summaries are labelled `aiGenerated: true`, and `urgentFlags` (chest pain, suicidal ideation, ...) are included.

## 6. Observability

* **LangSmith**: one trace per appointment with a span per stage, per Gemini call (tokens, latency, model) and the Deepgram call.
  The trace id is in the result. Only PII-masked text enters traces.
* **Latency and cost**: the result has `metrics.stage_ms`, `total_ms`, token counts and `cost_usd` (set the `*_PRICE_*` variables).
* **Local copy** (`OUTPUT_DIR`, disable with `SAVE_LOCAL_COPY=false`): `transcript.json`, `summary.json`, `run_report.json` per appointment. This is the
  second half of "transcript persistence = both" (backend API + local file). Files are created `0600`, folders `0700`.
* **Temp files**: videos, audio and the raw transcript in `WORK_DIR` are deleted after every run, even when it fails.

## 7. Privacy notes

* These files contain patient data: the local copy holds the raw transcript. Protect the folder (or turn it off), and set a retention policy.
* Free tiers of some providers may use submitted data to improve their products. Check the Gemini and Deepgram terms for your plan before real use.
* Masking is best-effort (NER can miss names, especially in code-mixed Hindi/Gujarati speech); Presidio's small model can also occasionally mask a drug name:
  tune `PII_SCORE_THRESHOLD` or use `PII_ENGINE=regex`.
* The LLM sees the masked transcript, so summaries contain markers like `<PERSON>` instead of names.

## 8. Tests

```bash
pip install -r requirements-dev.txt && python -m pytest -q
lint-imports        # checks the module boundaries described in section 9
```

27 tests in `tests/unit/<module>/` and `tests/integration/`: guardrails, full graph runs (happy path, retry, rejection, blocks, failure classification), backend client
(shapes, S3 parsing, error mapping, retries), Deepgram parsing, the CLI contract, and one integration test that runs a
local fake backend over real HTTP with a real video, real ffmpeg and real Presidio (skipped if ffmpeg is missing).

## 9. Layout

One Python package (`src/`, imported as `src`), split into modules that each own one job. A module exposes its
public API in its `__init__.py`; other modules import only from there.

```
src/
  cli/             command-line entry point (JSON result on stdout, exit codes)
  pipeline/        orchestration only
    nodes.py         the stages (fetch videos, extract audio, transcribe, save, guardrails, summarise, save)
    graph.py         LangGraph wiring between the stages
    ports.py         interfaces the pipeline depends on (+ the Deps bundle)
    container.py     the ONE place that picks concrete providers (Deepgram, Gemini, ffmpeg, ...)
    runner.py        runs one appointment, builds the result
  integrations/    adapters for external systems, independent of each other
    backend_api/     Node.js API client, payloads.py (JSON sent to your backend  <- edit me), video ref parsing
    storage/         S3 / HTTP video download, local output copy
    media/           ffmpeg
    stt/             Deepgram
    llm/             Gemini (LangChain)
  guardrails/      input/ (injection, LLM screen) and output/ (groundedness, safety, urgent flags, LLM judge)
  summarization/   ClinicalSummary schema, prompt, service, Markdown rendering
  transcription/   transcript models, provider interfaces, formatting
  privacy/         PII masking
  core/            settings (one section per module), errors, logging, metrics, LLM interface
clients/node/summarizer.js   Node.js wrapper
```

Dependencies only point downwards: `cli -> pipeline -> integrations -> guardrails -> summarization -> privacy |
transcription -> core`. Domain modules never import a vendor SDK, so switching Deepgram or Gemini means writing one
adapter in `integrations/` and changing `pipeline/container.py`. `lint-imports` enforces this (rules in `.importlinter`).

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| `config_error` | Fill the variables it lists in `.env` |
| `no AWS credentials found` | Set `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`, a profile, or run with an IAM role that can `s3:GetObject` |
| `video download refused (HTTP 403)` | The pre-signed URL expired: return a fresh one or an `s3://` path |
| `Can't find model 'en_core_web_sm'` | `python -m spacy download en_core_web_sm`, or `PII_ENGINE=regex` |
| `rejected` often | Read `guardrail_issues` in the result; common cause is quotes that do not match the transcript (ASR spelling of drug names) |
| Gemini model not found / quota | Set `GEMINI_MODEL` to a model your key can use |
