class PipelineError(Exception):
    """Base class."""


class TransientError(PipelineError):
    """Worth retrying later: network problems, HTTP 429/5xx, provider overload."""


class PermanentError(PipelineError):
    """Retrying will not help: unknown appointment, no video, no audio, bad credentials, no speech."""
