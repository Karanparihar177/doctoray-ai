"""Shared building blocks used by every module: settings, errors, logging, metrics and the LLM port."""
from src.core.config import (
    AppSettings, BackendSettings, GuardrailSettings, LlmSettings, MediaSettings, PrivacySettings, StorageSettings,
    SttSettings, get_settings,
)
from src.core.errors import PermanentError, PipelineError, TransientError
from src.core.llm import StructuredLlm, wrap_untrusted
from src.core.logging import appointment_id_var, log_event, setup_logging
from src.core.metrics import LlmUsage, RunMetrics

__all__ = [
    "AppSettings", "BackendSettings", "GuardrailSettings", "LlmSettings", "MediaSettings", "PrivacySettings",
    "StorageSettings", "SttSettings", "get_settings", "PermanentError", "PipelineError", "TransientError",
    "StructuredLlm", "wrap_untrusted", "appointment_id_var", "log_event", "setup_logging", "LlmUsage", "RunMetrics",
]
