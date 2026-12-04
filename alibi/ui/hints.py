"""The sergeant's hints: a nudge towards the next useful step, computed without the LLM.

Hints read the scenario's hidden parts (which answer reveals which clue, which clue breaks
which lie) but never name the culprit. They go, in order: a clue that would force the
confession and can be obtained now; then any other clue that can be obtained now; then a
lie the player can already break; then a push to accuse once the evidence is complete.
"""

from alibi.engine.state import Notebook
from alibi.nlu.labels import Intent
from alibi.scenarios.schema import Scenario

TOPICS = {
    Intent.WHEREABOUTS: "where they were",
    Intent.RELATIONSHIP_TO_VICTIM: "about the victim",
    Intent.MOTIVE: "who had a reason to want the victim dead",
    Intent.OBJECT_EVIDENCE: "whether they noticed or found anything unusual",
    Intent.ALIBI_OTHER: "what they saw of the others",
}
FALLBACK_HINT = "Talk to everyone, Inspector: where were they, and what did they see?"
READY_HINT = (
    "You hold what you need. Who had the chance, and which evidence proves it? "
    "Time to make your accusation."
)


def next_hint(scenario: Scenario, notebook: Notebook) -> str:
    """The most useful hint for the current state of the notebook."""
    held = set(notebook.clue_ids)
    required = list(scenario.confession.culprit_requires)
    others = [c.id for c in scenario.clues if c.id not in required]
    for clue_id in required + others:
        if clue_id in held:
            continue
        for suspect in scenario.suspects:
            for answer in suspect.canonical_answers:
                if clue_id in answer.reveals and set(answer.unlock) <= held:
                    topic = TOPICS[answer.intent]
                    return f"{suspect.name} may know more than they say. Ask them {topic}."
    broken = {e.text for e in notebook.entries if e.kind == "contradiction"}
    for suspect in scenario.suspects:
        for lie in suspect.lies:
            if any(lie.claim in text for text in broken):
                continue
            usable = [c for c in lie.breaks_on if c in held]
            if usable:
                clue = scenario.clue(usable[0]).name
                return f"Your {clue} does not fit what {suspect.name} told you. Show it to them."
    if set(required) <= held:
        return READY_HINT
    return FALLBACK_HINT
