"""Error raised by every chat client when no reply can be produced."""


class LLMError(RuntimeError):
    """Raised when the provider cannot produce a reply: retries exhausted or fatal error."""
