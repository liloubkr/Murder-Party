"""On-disk cache of LLM replies, used in development and tests to save quota."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from alibi.llm.base import ChatMessage


def cache_key(
    provider: str, model: str, messages: list[ChatMessage], params: dict[str, Any]
) -> str:
    """Return a stable hash of everything that determines a reply."""
    payload = {
        "provider": provider,
        "model": model,
        "messages": [m.model_dump() for m in messages],
        "params": params,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class DiskCache:
    """One JSON file per reply, named by its cache key."""

    def __init__(self, directory: Path) -> None:
        """Use `directory` for cache files; it is created on first write."""
        self.directory = directory

    def get(self, key: str) -> str | None:
        """Return the cached reply, or None on a miss."""
        path = self._path(key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["reply"]

    def set(self, key: str, reply: str) -> None:
        """Store a reply."""
        self.directory.mkdir(parents=True, exist_ok=True)
        # Write then rename so that an interrupted run never leaves a truncated entry.
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"reply": reply}, handle, ensure_ascii=False)
        os.replace(tmp, self._path(key))

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"
