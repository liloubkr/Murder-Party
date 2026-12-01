"""Evidence rule: what showing a clue to a suspect changes.

Showing a clue breaks every active lie of that suspect whose `breaks_on` lists it, and
unlocks every hidden secret whose `reveal_if` lists it. One matching clue is enough: the
scenario author lists alternatives, not a conjunction. The decision is the engine's alone;
the LLM only learns about it through the suspect's prompt.
"""

from pydantic import BaseModel, Field

from alibi.agents.suspect import SuspectState
from alibi.scenarios.schema import Lie, Suspect


class EvidenceEffect(BaseModel):
    """What one shown clue changed for one suspect."""

    state: SuspectState
    broken_lies: list[Lie] = Field(default_factory=list)
    revealed_secrets: list[str] = Field(default_factory=list)


def apply_evidence(suspect: Suspect, state: SuspectState, clue_id: str) -> EvidenceEffect:
    """Return the suspect's new state after the player shows `clue_id`.

    Lies already broken and secrets already revealed are not reported again.
    """
    broken = [
        lie
        for lie in suspect.lies
        if clue_id in lie.breaks_on and lie.about not in state.broken_lies
    ]
    revealed = [
        secret.fact
        for secret in suspect.secrets
        if clue_id in secret.reveal_if and secret.fact not in state.revealed_secrets
    ]
    new_state = SuspectState(
        broken_lies=state.broken_lies | {lie.about for lie in broken},
        revealed_secrets=state.revealed_secrets | set(revealed),
    )
    return EvidenceEffect(state=new_state, broken_lies=broken, revealed_secrets=revealed)
