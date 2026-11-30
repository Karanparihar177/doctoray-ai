"""Doctoray AI appointment summarizer: video call -> transcript -> guarded clinical summary -> Node.js backend.

Modules (dependencies point downwards only; enforced by import-linter, see pyproject.toml):
  cli, pipeline     orchestration: the LangGraph graph, the runner and the dependency container
  integrations      adapters for external systems: Node backend API, S3/local storage, ffmpeg, Deepgram, Gemini
  guardrails        input screening and output verification
  summarization     the ClinicalSummary contract, prompt and rendering
  transcription     transcript models, the speech-to-text port, formatting
  privacy           PII masking
  core              settings, errors, logging, metrics, LLM port
"""
