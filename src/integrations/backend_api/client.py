"""Client for your Node.js backend.

ASSUMED CONTRACT (adjust here / in payloads.py / via env if yours differs):
  GET  {BACKEND_BASE_URL}{BACKEND_VIDEOS_PATH}      -> video location(s) for the appointment. Accepted shapes:
         ["s3://bucket/key.mp4", ...]  |  ["https://presigned-url", ...]  |  ["recordings/42/call.mp4", ...]
         [{"url": "..."}, {"path": "..."}, {"key": "..."}]  or any of these wrapped in {"data": ...} / {"videos": ...}
  POST {BACKEND_BASE_URL}{BACKEND_TRANSCRIPT_PATH}  -> stores the transcript (method configurable)
  POST {BACKEND_BASE_URL}{BACKEND_SUMMARY_PATH}     -> stores the summary    (method configurable)
"""
from __future__ import annotations

import logging

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.core.config import BackendSettings
from src.core.errors import PermanentError, TransientError
from src.integrations.backend_api.payloads import build_document_summary_payload, build_summary_payload, build_transcript_payload
from src.integrations.backend_api.refs import extract_refs
from src.summarization.doc_schemas import DocumentSummary
from src.summarization.schemas import ClinicalSummary

logger = logging.getLogger(__name__)


class BackendClient:
    def __init__(self, settings: BackendSettings, dry_run: bool = False):
        self.s = settings
        self.base = settings.base_url.rstrip("/")
        self.dry_run = dry_run

    def _headers(self) -> dict[str, str]:
        if not self.s.api_token:
            return {}
        scheme = f"{self.s.auth_scheme} " if self.s.auth_scheme else ""
        return {self.s.auth_header: f"{scheme}{self.s.api_token}"}

    @retry(retry=retry_if_exception_type(TransientError), stop=stop_after_attempt(3),
           wait=wait_exponential(multiplier=2, max=20), reraise=True)
    def _send(self, method: str, path: str, entity_id: str, what: str, json: dict | None = None):
        url = f"{self.base}{path.format(appointment_id=entity_id, document_id=entity_id)}"
        try:
            resp = httpx.request(method, url, headers=self._headers(), json=json, timeout=self.s.timeout_seconds)
        except httpx.HTTPError as exc:
            raise TransientError(f"{what}: backend unreachable: {exc}") from exc
        if resp.status_code == 404:
            raise PermanentError(f"{what}: {entity_id} not found (404)")
        if resp.status_code in (401, 403):
            raise PermanentError(f"{what}: backend rejected the credentials ({resp.status_code})")
        if resp.status_code in (408, 429) or resp.status_code >= 500:
            raise TransientError(f"{what}: backend returned HTTP {resp.status_code}")
        if resp.status_code >= 400:
            raise PermanentError(f"{what}: backend returned HTTP {resp.status_code}: {resp.text[:300]}")
        return resp

    # ---- read
    def get_video_refs(self, appointment_id: str) -> list[str]:
        resp = self._send("GET", self.s.videos_path, appointment_id, "fetch videos")
        refs = extract_refs(resp.json())
        if not refs:
            raise PermanentError(f"appointment {appointment_id} has no video")
        return refs

    def get_document_refs(self, document_id: str) -> list[str]:
        resp = self._send("GET", self.s.documents_path, document_id, "fetch documents")
        refs = extract_refs(resp.json())
        if not refs:
            raise PermanentError(f"document {document_id} has no file")
        return refs

    # ---- write (the JSON bodies are built in payloads.py)
    def save_transcript(
        self,
        appointment_id: str,
        transcript: dict,
        text: str,
        status: int = 1,
        error_message: str | None = None,
        error: dict | None = None,
    ) -> None:
        if self.dry_run:
            logger.info("dry-run: transcript not sent to backend")
            return
        self._send(self.s.transcript_method, self.s.transcript_path, appointment_id, "save transcript",
                   build_transcript_payload(transcript, text, status=status, error_message=error_message, error=error))

    def save_summary(
        self,
        appointment_id: str,
        summary: ClinicalSummary | None,
        markdown: str,
        meta: dict,
        status: int = 1,
        error_message: str | None = None,
        error: dict | None = None,
    ) -> None:
        if self.dry_run:
            logger.info("dry-run: summary not sent to backend")
            return
        self._send(self.s.summary_method, self.s.summary_path, appointment_id, "save summary",
                   build_summary_payload(summary, markdown, meta, status=status, error_message=error_message, error=error))

    def save_document_summary(
        self,
        document_id: str,
        summary: DocumentSummary | None,
        markdown: str,
        meta: dict,
        status: int = 1,
        error_message: str | None = None,
        error: dict | None = None,
    ) -> None:
        if self.dry_run:
            logger.info("dry-run: document summary not sent to backend")
            return
        self._send(
            self.s.document_summary_method,
            self.s.document_summary_path,
            document_id,
            "save document summary",
            build_document_summary_payload(
                summary, markdown, meta, status=status, error_message=error_message, error=error
            ),
        )
