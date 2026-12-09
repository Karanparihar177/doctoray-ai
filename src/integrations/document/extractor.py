"""Extracts plain text from documents: TXT/MD/CSV, PDF (pypdf + Gemini OCR fallback), and images (Gemini Vision)."""
from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

from langchain_core.messages import HumanMessage

from src.core.config import LlmSettings
from src.core.errors import PermanentError, TransientError

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".log", ".text"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
PDF_EXTENSIONS = {".pdf"}

_OCR_PROMPT = (
    "Extract all text from this clinical document verbatim. "
    "Preserve headings, bullet points, numbers, dosages, and tables as plain text. "
    "Do not summarize or add commentary."
)


def _is_retryable_vision_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(k in text for k in ("429", "rate limit", "resource_exhausted", "quota", "503", "overloaded", "timeout"))


class DocumentExtractor:
    """Extracts readable text from PDF, image, or plain-text files."""

    def __init__(self, llm_settings: LlmSettings, vision_model=None):
        self._llm_settings = llm_settings
        self._vision_model = vision_model

    def _get_vision_model(self):
        if self._vision_model is None:
            if not self._llm_settings.gemini_api_key:
                raise PermanentError("GEMINI_API_KEY is required to extract text from images or scanned PDFs")
            from langchain_google_genai import ChatGoogleGenerativeAI

            kwargs: dict = {
                "model": self._llm_settings.gemini_model,
                "google_api_key": self._llm_settings.gemini_api_key,
                "timeout": self._llm_settings.llm_timeout_seconds,
                "max_retries": 2,
            }
            if self._llm_settings.gemini_temperature is not None:
                kwargs["temperature"] = self._llm_settings.gemini_temperature
            self._vision_model = ChatGoogleGenerativeAI(**kwargs)
        return self._vision_model

    def _extract_with_vision(self, path: Path, mime_type: str) -> str:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        if mime_type == "application/pdf":
            media_part = {"type": "media", "mime_type": "application/pdf", "data": b64}
        else:
            media_part = {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}}

        msg = HumanMessage(content=[{"type": "text", "text": _OCR_PROMPT}, media_part])
        try:
            resp = self._get_vision_model().invoke([msg], config={"run_name": "document_ocr", "tags": ["document", "ocr"]})
        except PermanentError:
            raise
        except Exception as exc:
            if _is_retryable_vision_error(exc):
                raise TransientError(f"Document OCR failed: {exc}") from exc
            raise PermanentError(f"Document OCR failed: {exc}") from exc

        content = resp.content if hasattr(resp, "content") else str(resp)
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", p)) if isinstance(p, dict) else str(p) for p in content)
        return str(content).strip()

    @staticmethod
    def _extract_pdf_text(path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p).strip()

    def extract(self, path: Path) -> str:
        if not path.is_file():
            raise PermanentError(f"document not found: {path}")
        ext = path.suffix.lower()
        if ext in TEXT_EXTENSIONS:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        elif ext in PDF_EXTENSIONS:
            text = self._extract_pdf_text(path)
            if len(text) < 10:  # scanned PDF without selectable text: fall back to Gemini OCR
                text = self._extract_with_vision(path, "application/pdf")
        elif ext in IMAGE_EXTENSIONS:
            mime = mimetypes.guess_type(path.name)[0] or f"image/{ext.lstrip('.')}"
            text = self._extract_with_vision(path, mime)
        else:
            raise PermanentError(f"unsupported document format '{ext}' (supported: PDF, images, txt/md/csv/json)")

        if not text:
            raise PermanentError(f"no readable text found in document: {path.name}")
        return text
