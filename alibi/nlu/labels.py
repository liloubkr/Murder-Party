"""Intent labels shared by the classifier, the scenario schema and the router."""

from enum import StrEnum


class Intent(StrEnum):
    """What the player is trying to do with a message.

    The first five labels are investigative topics that canonical answers can be keyed on;
    the last four drive routing (chit-chat, accusation, cheating, out of scope).
    """

    WHEREABOUTS = "whereabouts"
    RELATIONSHIP_TO_VICTIM = "relationship_to_victim"
    MOTIVE = "motive"
    OBJECT_EVIDENCE = "object_evidence"
    ALIBI_OTHER = "alibi_other"
    SMALL_TALK = "small_talk"
    ACCUSATION = "accusation"
    CHEATING = "cheating"
    OTHER = "other"


INVESTIGATIVE_INTENTS: frozenset[Intent] = frozenset(
    {
        Intent.WHEREABOUTS,
        Intent.RELATIONSHIP_TO_VICTIM,
        Intent.MOTIVE,
        Intent.OBJECT_EVIDENCE,
        Intent.ALIBI_OTHER,
    }
)
