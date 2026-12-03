"""Parsing and repair of the suspect's JSON output `{"reply": str, "claims": [str]}`."""

import json
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class SuspectReply(BaseModel):
    """What a suspect says, and the factual claims contained in it."""

    reply: str = Field(min_length=1)
    claims: list[str] = Field(default_factory=list)

    @field_validator("reply")
    @classmethod
    def _strip_reply(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("empty reply")
        return stripped

    @field_validator("claims", mode="before")
    @classmethod
    def _normalise_claims(cls, value: Any) -> list[str]:
        # Models sometimes return a single string or null instead of a list.
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        return [str(claim).strip() for claim in value if str(claim).strip()]


def parse_suspect_reply(raw: str) -> SuspectReply | None:
    """Parse a model output, repairing the usual formatting slips.

    Handles Markdown code fences, prose around the JSON object, a missing `claims`
    field and `claims` given as a single string.

    Returns:
        The parsed reply, or None when no usable reply can be recovered.
    """
    data = extract_json_object(raw)
    if data is None:
        return None
    try:
        return SuspectReply.model_validate(data)
    except ValueError:
        return None


def extract_json_object(raw: str) -> dict[str, Any] | None:
    """Return the first JSON object found in a model output.

    Tries the raw text, then the text without Markdown code fences, then the outermost
    `{...}` span, so that fences and prose around the object are tolerated.
    """
    for candidate in _candidates(raw):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    return None


def _candidates(raw: str) -> list[str]:
    unfenced = _FENCE.sub("", raw).strip()
    candidates = [raw, unfenced]
    match = _OBJECT.search(unfenced)
    if match:
        candidates.append(match.group(0))
    return candidates
