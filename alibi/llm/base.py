"""Provider-agnostic chat interface that every LLM client implements."""

from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

Role = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """One message of an OpenAI-style chat conversation."""

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


@runtime_checkable
class ChatClient(Protocol):
    """Anything that turns a conversation into one assistant reply."""

    def chat(self, messages: list[ChatMessage], **opts: Any) -> str:
        """Return the assistant reply to `messages`.

        Args:
            messages: Full conversation, system prompt first.
            **opts: Provider options such as `temperature` or `json_mode`.

        Returns:
            The raw text of the reply (JSON text when `json_mode=True`).
        """
        ...
