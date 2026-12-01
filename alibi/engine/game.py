"""Game engine: the real `GameSession`, running the turn pipeline for one game.

Turn pipeline (this version): shown evidence -> engine-controlled lie-breaking, else intent
classification -> router -> canonical answer or one suspect-agent LLM call -> statement
ledger -> notebook. Guards and the NLI consistency check plug into `ask` next.
"""

import logging
from dataclasses import dataclass, field

from alibi.agents.suspect import Exchange, SuspectAgent, SuspectState
from alibi.engine.api import (
    Accusation,
    CaseBriefing,
    ClueCard,
    GameOverError,
    ReplySource,
    TurnResult,
    Verdict,
)
from alibi.engine.confession import judge_accusation
from alibi.engine.evidence import apply_evidence
from alibi.engine.router import DEFAULT_CONFIDENCE_THRESHOLD, select_canonical_answer
from alibi.engine.state import GamePhase, GameState, Notebook, NotebookEntry
from alibi.llm.base import ChatClient
from alibi.nlu.base import IntentClassifier
from alibi.nlu.keyword_intent import KeywordIntentClassifier
from alibi.scenarios.schema import CanonicalAnswer, Clue, Lie, Scenario, Suspect

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 1000


@dataclass
class _Draft:
    """Reply chosen for one turn, before it is recorded."""

    reply: str
    claims: list[str]
    source: ReplySource
    canonical: CanonicalAnswer | None = None
    broken_lies: list[Lie] = field(default_factory=list)


class GameEngine:
    """One game of one scenario, from briefing to verdict."""

    def __init__(
        self,
        scenario: Scenario,
        client: ChatClient,
        classifier: IntentClassifier | None = None,
        canonical_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ) -> None:
        """Start a game with the initial clues already in the notebook.

        Args:
            scenario: A validated scenario.
            client: Chat client shared by all suspect agents.
            classifier: Intent classifier; the keyword baseline when omitted.
            canonical_threshold: Minimum classifier confidence to serve a canonical answer.
        """
        self.scenario = scenario
        self.state = GameState(scenario_id=scenario.id)
        self._classifier = classifier or KeywordIntentClassifier()
        self._threshold = canonical_threshold
        self._agents = {s.id: SuspectAgent(scenario, s.id, client) for s in scenario.suspects}
        self._transcripts: dict[str, list[TurnResult]] = {s.id: [] for s in scenario.suspects}
        for clue in scenario.clues:
            if clue.initial:
                self.state.notebook.add_clue(clue.id, clue.name)

    @property
    def phase(self) -> GamePhase:
        """Current phase of the game."""
        return self.state.phase

    def briefing(self) -> CaseBriefing:
        """Return the public case summary."""
        return CaseBriefing.from_scenario(self.scenario)

    def ask(self, suspect_id: str, message: str, evidence: str | None = None) -> TurnResult:
        """Process one player message to one suspect, optionally showing a clue.

        Args:
            suspect_id: Suspect being questioned.
            message: The player's message.
            evidence: Id of a discovered clue shown along with the message.

        Raises:
            KeyError: If `suspect_id` or `evidence` is unknown.
            ValueError: If the message is empty or too long, or `evidence` is not discovered.
            GameOverError: If the game is finished.
        """
        self._ensure_running()
        suspect = self.scenario.suspect(suspect_id)
        message = message.strip()
        if not message or len(message) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message must be 1 to {MAX_MESSAGE_CHARS} characters")
        shown = self._shown_clue(evidence)
        self.state.turn += 1

        broken = self._apply_evidence(suspect, shown) if shown else []
        if broken:
            draft = _Draft(
                reply=" ".join(lie.admission for lie in broken),
                claims=[lie.admission for lie in broken],
                source="canonical",
                broken_lies=broken,
            )
        else:
            draft = self._answer(suspect, message, shown)

        new_clues, clue_entries = self._reveal(draft.canonical, suspect)
        lie_entries = self._flag_broken_lies(suspect, draft.broken_lies, shown)
        statement_entries = self._record(
            suspect, _with_shown_note(message, shown), draft.reply, draft.claims
        )
        result = TurnResult(
            suspect_id=suspect.id,
            player_message=message,
            reply=draft.reply,
            source=draft.source,
            new_clues=new_clues,
            new_entries=clue_entries + lie_entries + statement_entries,
        )
        self._transcripts[suspect.id].append(result)
        return result

    def transcript(self, suspect_id: str) -> list[TurnResult]:
        """Return past turns with this suspect, oldest first."""
        self.scenario.suspect(suspect_id)
        return list(self._transcripts[suspect_id])

    def notebook(self) -> Notebook:
        """Return a copy of the notebook."""
        return self.state.notebook.model_copy(deep=True)

    def accuse(self, accusation: Accusation) -> Verdict:
        """End the game and return the engine's verdict.

        Raises:
            KeyError: If the accused suspect is unknown.
            ValueError: If the evidence cites a clue that has not been discovered.
            GameOverError: If the game is already finished.
        """
        self._ensure_running()
        undiscovered = set(accusation.evidence) - set(self.state.notebook.clue_ids)
        if undiscovered:
            raise ValueError(f"evidence not discovered yet: {sorted(undiscovered)}")
        verdict = judge_accusation(self.scenario, accusation)
        self.state.phase = "finished"
        return verdict

    def _shown_clue(self, evidence: str | None) -> Clue | None:
        if evidence is None:
            return None
        clue = self.scenario.clue(evidence)
        if not self.state.notebook.has_clue(clue.id):
            raise ValueError(f"evidence not discovered yet: {clue.id}")
        return clue

    def _apply_evidence(self, suspect: Suspect, shown: Clue) -> list[Lie]:
        """Update the suspect's state for the shown clue; return the lies it broke."""
        effect = apply_evidence(suspect, self._suspect_state(suspect), shown.id)
        self.state.suspect_states[suspect.id] = effect.state
        if effect.broken_lies or effect.revealed_secrets:
            logger.info(
                "evidence %s on %s: broke %s, revealed %d secret(s)",
                shown.id,
                suspect.id,
                [lie.about for lie in effect.broken_lies],
                len(effect.revealed_secrets),
            )
        return effect.broken_lies

    def _answer(self, suspect: Suspect, message: str, shown: Clue | None) -> _Draft:
        """Serve a canonical answer when the router allows it, else ask the suspect agent."""
        prediction = self._classifier.predict(message)
        state = self._suspect_state(suspect)
        canonical = select_canonical_answer(
            suspect,
            prediction,
            set(self.state.notebook.clue_ids),
            self._threshold,
            state.broken_lies,
        )
        logger.info(
            "turn %d %s intent=%s conf=%.2f canonical=%s",
            self.state.turn,
            suspect.id,
            prediction.intent,
            prediction.confidence,
            canonical is not None,
        )
        if canonical is not None:
            return _Draft(canonical.text, [canonical.text], "canonical", canonical)
        result = self._agents[suspect.id].respond(
            _with_shown_note(message, shown),
            self.state.histories.get(suspect.id, []),
            state,
            self.state.ledger.claims_of(suspect.id),
        )
        source: ReplySource = "llm" if result.parsed else "fallback"
        return _Draft(result.reply.reply, result.reply.claims, source)

    def _suspect_state(self, suspect: Suspect) -> SuspectState:
        return self.state.suspect_states.get(suspect.id, SuspectState())

    def _reveal(
        self, answer: CanonicalAnswer | None, suspect: Suspect
    ) -> tuple[list[ClueCard], list[NotebookEntry]]:
        """Add the answer's clues to the notebook; return the new cards and entries."""
        cards: list[ClueCard] = []
        entries: list[NotebookEntry] = []
        for clue_id in answer.reveals if answer else []:
            clue = self.scenario.clue(clue_id)
            if self.state.notebook.add_clue(clue.id, clue.name, suspect_id=suspect.id):
                cards.append(ClueCard.from_clue(clue))
                entries.append(self.state.notebook.entries[-1])
        return cards, entries

    def _flag_broken_lies(
        self, suspect: Suspect, broken: list[Lie], shown: Clue | None
    ) -> list[NotebookEntry]:
        """Record each broken lie as a planned contradiction in the notebook."""
        entries = [
            NotebookEntry(
                kind="contradiction",
                text=f'{suspect.name} claimed "{lie.claim}" but now admits "{lie.admission}"',
                suspect_id=suspect.id,
                clue_id=shown.id if shown else None,
            )
            for lie in broken
        ]
        for entry in entries:
            self.state.notebook.add_entry(entry)
        return entries

    def _record(
        self, suspect: Suspect, message: str, reply: str, claims: list[str]
    ) -> list[NotebookEntry]:
        """Store the exchange and the new claims; return the notebook entries created."""
        self.state.histories.setdefault(suspect.id, []).append(
            Exchange(player_message=message, reply=reply, claims=claims)
        )
        added = self.state.ledger.add(suspect.id, claims, self.state.turn)
        entries = [
            NotebookEntry(kind="statement", text=f"{suspect.name}: {claim}", suspect_id=suspect.id)
            for claim in added
        ]
        for entry in entries:
            self.state.notebook.add_entry(entry)
        return entries

    def _ensure_running(self) -> None:
        if self.state.phase == "finished":
            raise GameOverError("the game is over")


def _with_shown_note(message: str, shown: Clue | None) -> str:
    """Append a stage direction telling the suspect which clue the inspector shows."""
    if shown is None:
        return message
    return f"{message}\n[The inspector shows you: {shown.name}. {shown.description}]"
