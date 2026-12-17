"""Errors raised by the LLM layer."""


class LLMError(Exception):
    """A model call failed and retrying the same model will not help."""


class TransientLLMError(LLMError):
    """Throttling, a timeout or a 5xx: worth retrying."""


class StructuredOutputError(LLMError):
    """The model did not return JSON matching the requested schema."""


class LLMUnavailableError(LLMError):
    """Every configured model failed."""
