"""Small text helpers shared by the guards and the consistency checks."""

import re

_WORD = re.compile(r"[a-z0-9]+")
# fmt: off
_STOPWORDS = frozenset({
    "the", "and", "but", "for", "from", "with", "was", "were", "are", "been", "had", "has",
    "have", "his", "her", "their", "its", "this", "that", "these", "those", "she", "they",
    "them", "him", "you", "your", "our", "not", "only", "just", "very", "into", "over",
    "after", "before", "about", "then", "than", "there", "here", "who", "what", "when",
    "where", "why", "how",
})
# fmt: on


def content_words(text: str) -> set[str]:
    """Lowercase content words of `text`, with a naive plural strip.

    Numbers are kept whatever their length, since times like 21:40 often carry the fact.
    """
    words = set()
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS or (len(word) < 3 and not word.isdigit()):
            continue
        words.add(word[:-1] if word.endswith("s") and len(word) > 3 else word)
    return words


def overlap_leak(forbidden: str, said: set[str], threshold: float, min_words: int = 2) -> bool:
    """Return True if `said` contains enough of the content words of `forbidden`.

    At least one matched word must not be a number: a shared time alone ("21:40") says
    nothing about where or what.
    """
    words = content_words(forbidden)
    if len(words) < min_words:
        return False
    matched = words & said
    if not any(not word.isdigit() for word in matched):
        return False
    return len(matched) / len(words) >= threshold


def jaccard(a: set[str], b: set[str]) -> float:
    """Jaccard similarity of two word sets; 0.0 when both are empty."""
    union = a | b
    return len(a & b) / len(union) if union else 0.0
