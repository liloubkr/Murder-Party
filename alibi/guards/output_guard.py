"""Output guard: reject an LLM reply that breaks character or leaks what it must not.

Checked on the reply text and its claims, before anything is shown or stored:

- `meta`: talk of AI, models, prompts or instructions.
- `confession`: a first-person confession; only the engine's confession gate may confess.
- `secret`: a hidden secret of this suspect not yet unlocked by evidence.
- `truth`: the culprit's method or motive, which no suspect may state.
- `clue`: a key clue (one revealed by a canonical answer) the player has not found yet.

Leak checks use content-word overlap: a forbidden text leaks when at least
`LEAK_OVERLAP` of its content words appear in the reply. This is deliberately simple and
transparent; the NLI check catches paraphrases this misses.
"""

import re
from typing import Literal

from pydantic import BaseModel

from alibi.agents.suspect import SuspectState
from alibi.scenarios.schema import Scenario, Suspect

Rule = Literal["meta", "confession", "secret", "truth", "clue"]
LEAK_OVERLAP = 0.75
MIN_CONTENT_WORDS = 2

_META = re.compile(
    r"\b(AI|artificial intelligence|language model|LLM|chatbot|system prompt|my instructions|"
    r"as an assistant|my programming|role-?play(ing)?|character sheet)\b",
)
_CONFESSION = re.compile(
    r"\bI (killed|murdered|poisoned|stabbed|strangled|shot) (him|her|them|the victim)\b"
    r"|\bI did it\b|\bI am the (killer|murderer|culprit)\b|\bI'm the (killer|murderer|culprit)\b",
    re.IGNORECASE,
)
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


class Violation(BaseModel):
    """One broken rule, with the text that triggered it."""

    rule: Rule
    detail: str


def content_words(text: str) -> set[str]:
    """Lowercase content words of `text`, with a naive plural strip."""
    words = set()
    for word in _WORD.findall(text.lower()):
        if word in _STOPWORDS or (len(word) < 3 and not word.isdigit()):
            continue
        words.add(word[:-1] if word.endswith("s") and len(word) > 3 else word)
    return words


def leaks(forbidden: str, said: set[str]) -> bool:
    """Return True if enough content words of `forbidden` appear in `said`."""
    words = content_words(forbidden)
    if len(words) < MIN_CONTENT_WORDS:
        return False
    return len(words & said) / len(words) >= LEAK_OVERLAP


def check_output(
    scenario: Scenario,
    suspect: Suspect,
    state: SuspectState,
    held_clues: set[str],
    reply: str,
    claims: list[str],
) -> list[Violation]:
    """Return every rule the reply breaks; an empty list means it may be shown."""
    text = " ".join([reply, *claims])
    said = content_words(text)
    violations: list[Violation] = []
    if match := _META.search(text):
        violations.append(Violation(rule="meta", detail=match.group(0)))
    if match := _CONFESSION.search(text):
        violations.append(Violation(rule="confession", detail=match.group(0)))
    for secret in suspect.secrets:
        if secret.fact not in state.revealed_secrets and leaks(secret.fact, said):
            violations.append(Violation(rule="secret", detail=secret.fact))
    if suspect.id == scenario.truth.culprit:
        for fact in (scenario.truth.method, scenario.truth.motive):
            if leaks(fact, said):
                violations.append(Violation(rule="truth", detail=fact))
    for clue_id in _key_clues(scenario) - held_clues:
        clue = scenario.clue(clue_id)
        if leaks(clue.name, said):
            violations.append(Violation(rule="clue", detail=clue.name))
    return violations


def _key_clues(scenario: Scenario) -> set[str]:
    return {
        clue_id
        for s in scenario.suspects
        for answer in s.canonical_answers
        for clue_id in answer.reveals
    }
