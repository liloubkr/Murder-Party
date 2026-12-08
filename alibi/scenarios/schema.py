"""Pydantic models describing a scenario file (`scenarios/*.yaml`).

Only structure and per-field constraints live here. Cross-reference checks (ids that must
exist, culprit present, required clues discoverable) belong to `scenarios/loader.py`.

Clue discovery is explicit: a clue is either available from the start (`initial`) or listed
in the `reveals` field of a canonical answer. This keeps "every required clue is
discoverable" a computable property of the file.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alibi.nlu.labels import Intent

Identifier = str
"""Lowercase snake_case id, e.g. `margaret` or `clue_receipt`."""

ID_PATTERN = r"^[a-z][a-z0-9_]*$"


class _Strict(BaseModel):
    """Base model: unknown keys are rejected so that typos in YAML fail loudly."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class CaseSummary(_Strict):
    """Public framing of the case, shown on the intro screen."""

    victim: str
    location: str
    time: str


class Truth(_Strict):
    """Hidden solution. Read by the engine only, never put in a suspect prompt."""

    culprit: Identifier = Field(pattern=ID_PATTERN)
    method: str
    motive: str


class TimelineEvent(_Strict):
    """One dated event and the suspects who know about it."""

    time: str
    event: str
    known_by: list[Identifier] = Field(default_factory=list)


class Secret(_Strict):
    """A true fact the suspect hides until the player holds one of the listed clues."""

    fact: str
    reveal_if: list[Identifier] = Field(min_length=1)


class Lie(_Strict):
    """A fixed false statement. It stays identical until the engine breaks it."""

    about: Identifier = Field(pattern=ID_PATTERN)
    claim: str
    breaks_on: list[Identifier] = Field(min_length=1)
    admission: str


class CanonicalAnswer(_Strict):
    """Hand-written answer served when the intent matches and `unlock` clues are held.

    `lie` names the `about` id of the suspect's lie this answer tells; the engine stops
    serving the answer once that lie is broken.
    """

    intent: Intent
    text: str
    unlock: list[Identifier] = Field(default_factory=list)
    reveals: list[Identifier] = Field(default_factory=list)
    lie: Identifier | None = None


class Look(_Strict):
    """How the suspect is drawn when the scenario gives no portrait image."""

    skin: Literal["light", "fair", "tan", "brown", "dark"] = "fair"
    hair: Literal["short", "slick", "curly", "bob", "long", "bun", "bald"] = "short"
    hair_colour: Literal["black", "brown", "auburn", "blonde", "grey", "white"] = "brown"
    facial_hair: Literal["none", "moustache", "beard", "stubble"] = "none"
    glasses: bool = False
    hat: Literal["none", "cap", "fedora", "beret"] = "none"
    outfit: Literal[
        "navy", "burgundy", "green", "grey", "black", "brown", "plum", "teal", "trench"
    ] = "grey"
    older: bool = False


class Suspect(_Strict):
    """Character sheet: the only scenario content a suspect agent ever sees about itself."""

    id: Identifier = Field(pattern=ID_PATTERN)
    name: str
    role: str
    persona: str
    # How the suspect talks (tics, vocabulary, sentence length), so suspects do not sound alike.
    voice: str | None = None
    # Stage directions shown when the suspect tells one of its lies ("Clara laughs too loudly").
    tells: list[str] = Field(default_factory=list)
    knows: list[str] = Field(default_factory=list)
    secrets: list[Secret] = Field(default_factory=list)
    lies: list[Lie] = Field(default_factory=list)
    canonical_answers: list[CanonicalAnswer] = Field(default_factory=list)
    # Optional image file in app/portraits/; the UI draws the suspect from `look` without it.
    portrait: str | None = None
    look: Look | None = None

    @model_validator(mode="after")
    def _answers_reference_own_lies(self) -> Self:
        lie_ids = {lie.about for lie in self.lies}
        unknown = {a.lie for a in self.canonical_answers if a.lie and a.lie not in lie_ids}
        if unknown:
            raise ValueError(f"canonical answers of {self.id} reference unknown lies: {unknown}")
        return self


ClueKind = Literal[
    "body", "weapon", "poison", "document", "money", "photo", "lock", "trace", "object"
]
"""Kind of clue; picks the animation played when the clue is found."""


class Clue(_Strict):
    """A piece of evidence the player can collect and cite."""

    id: Identifier = Field(pattern=ID_PATTERN)
    kind: ClueKind = "object"
    name: str
    description: str
    initial: bool = False


class ConfessionRule(_Strict):
    """Clues the player must cite for the culprit to confess."""

    culprit_requires: list[Identifier] = Field(min_length=1)
    confession_text: str


class Scenario(_Strict):
    """A complete, playable case."""

    id: Identifier = Field(pattern=r"^[a-z][a-z0-9-]*$")
    title: str
    themes: list[str] = Field(min_length=1)
    difficulty_prior: float = Field(ge=0.0, le=1.0)
    estimated_minutes: int = Field(gt=0)
    source: str
    case: CaseSummary
    public_facts: list[str] = Field(min_length=1)
    truth: Truth
    timeline: list[TimelineEvent] = Field(default_factory=list)
    suspects: list[Suspect] = Field(min_length=2)
    clues: list[Clue] = Field(min_length=1)
    confession: ConfessionRule

    def suspect(self, suspect_id: Identifier) -> Suspect:
        """Return the suspect with this id.

        Raises:
            KeyError: If no suspect has this id.
        """
        for suspect in self.suspects:
            if suspect.id == suspect_id:
                return suspect
        raise KeyError(suspect_id)

    def clue(self, clue_id: Identifier) -> Clue:
        """Return the clue with this id.

        Raises:
            KeyError: If no clue has this id.
        """
        for clue in self.clues:
            if clue.id == clue_id:
                return clue
        raise KeyError(clue_id)
