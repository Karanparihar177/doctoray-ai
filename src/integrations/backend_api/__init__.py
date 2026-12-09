"""Node.js backend API: fetch video references, save transcript and summary."""
from src.integrations.backend_api.client import BackendClient
from src.integrations.backend_api.payloads import build_document_summary_payload, build_summary_payload, build_transcript_payload
from src.integrations.backend_api.refs import extract_refs

__all__ = ["BackendClient", "build_document_summary_payload", "build_summary_payload", "build_transcript_payload", "extract_refs"]
