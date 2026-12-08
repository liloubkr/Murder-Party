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
# Words that negate or order a fact; stopwords for overlap, decisive for restatements.
_POLARITY_WORDS = frozenset({
    "not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "without", "only",
    "after", "before", "until", "since", "cannot", "didn", "wasn", "weren", "isn", "don",
    "doesn", "couldn", "wouldn", "hadn", "haven", "hasn", "won",
})
# fmt: on
_LETTERS = re.compile(r"[a-z]+")
_SENTENCE_END = re.compile(r"[.;!?]")  # not ":", which splits times like 23:00
MIN_RESTATEMENT_WORDS = 2
# A new question starts after "?", or after a comma, "and" or "or" followed by a question
# word: "how did you get on with him, did anyone want him dead, and who was there?"
_QUESTION_BREAK = re.compile(
    r"\?\s+|(?:,\s+(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)"
    r"(?=(?:how|what|who|whom|where|when|why|which|did|do|does|"
    r"were|was|is|are|have|had|has|can|could|would|will)\b)",
    re.IGNORECASE,
)
MIN_QUESTION_WORDS = 3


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


def split_questions(message: str) -> list[str]:
    """Split a message that asks several questions into one part per question.

    Parts shorter than `MIN_QUESTION_WORDS` words are dropped ("and why?"). A message with a
    single question comes back as one part.
    """
    parts = [part.strip(" ,") for part in _QUESTION_BREAK.split(message)]
    questions = [part for part in parts if len(part.split()) >= MIN_QUESTION_WORDS]
    return questions if len(questions) > 1 else [message]


def is_restatement(claim: str, reference: str) -> bool:
    """Return True if `claim` only repeats `reference`.

    The claim must repeat one sentence of the reference: all its content words appear in
    that sentence, and both carry exactly the same words that flip or order a fact (not,
    never, only, before, after...), so that "I saw Ben" does not restate "I never saw Ben".
    Checked on the labelled NLI pairs: it skips no contradiction.
    """
    words = content_words(claim)
    if len(words) < MIN_RESTATEMENT_WORDS:
        return False
    polarity = _polarity(claim)
    return any(
        words <= content_words(sentence) and polarity == _polarity(sentence)
        for sentence in _SENTENCE_END.split(reference)
    )


def _polarity(text: str) -> set[str]:
    return set(_LETTERS.findall(text.lower())) & _POLARITY_WORDS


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
