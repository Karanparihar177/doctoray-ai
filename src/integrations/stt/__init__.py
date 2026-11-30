"""Speech-to-text providers. Implements transcription.SttProvider."""
from src.integrations.stt.deepgram import DeepgramStt

__all__ = ["DeepgramStt"]
