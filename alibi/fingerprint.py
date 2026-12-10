"""Content fingerprint of data files, used to tell when cached data or a model is stale."""

import hashlib
from collections.abc import Iterable
from pathlib import Path


def fingerprint(paths: Iterable[Path]) -> str:
    """Return a SHA-256 of the names and contents of `paths`, in sorted order.

    Names are hashed too, so renaming or removing a file changes the fingerprint.
    """
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8"))
        # Fixed-length content hash, so a name and a content cannot run into each other.
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
