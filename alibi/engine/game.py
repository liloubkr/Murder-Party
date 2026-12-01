"""Game engine: the real `GameSession`, running the turn pipeline for one game.

Turn pipeline (this version): intent classification -> router -> canonical answer or one
suspect-agent LLM call -> statement ledger -> notebook. Guards, evidence presentation and
the NLI consistency check plug into `ask` in the next iteration.
"""

import logging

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
from alibi.engine.router import DEFAULT_CONFIDENCE_THRESHOLD, select_canonical_answer
from alibi.engine.state import GamePhase, GameState, Notebook, NotebookEntry
from alibi.llm.base import ChatClient
from alibi.nlu.base import IntentClassifier
from alibi.nlu.keyword_intent import KeywordIntentClassifier
from alibi.scenarios.schema import CanonicalAnswer, Scenario, Suspect

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 1000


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

    def ask(self, suspect_id: str, message: str) -> TurnResult:
        """Process one player message to one suspect.

        Raises:
            KeyError: If `suspect_id` is unknown.
            ValueError: If the message is empty or longer than `MAX_MESSAGE_CHARS`.
            GameOverError: If the game is finished.
        """
        self._ensure_running()
        suspect = self.scenario.suspect(suspect_id)
        message = message.strip()
        if not message or len(message) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message must be 1 to {MAX_MESSAGE_CHARS} characters")
        self.state.turn += 1

        prediction = self._classifier.predict(message)
        held = set(self.state.notebook.clue_ids)
        canonical = select_canonical_answer(suspect, prediction, held, self._threshold)
        logger.info(
            "turn %d %s intent=%s conf=%.2f canonical=%s",
            self.state.turn,
            suspect.id,
            prediction.intent,
            prediction.confidence,
            canonical is not None,
        )
        if canonical is not None:
            reply, claims, source = canonical.text, [canonical.text], "canonical"
        else:
            reply, claims, source = self._agent_reply(suspect, message)

        new_clues, clue_entries = self._reveal(canonical, suspect) if canonical else ([], [])
        statement_entries = self._record(suspect, message, reply, claims)
        result = TurnResult(
            suspect_id=suspect.id,
            player_message=message,
            reply=reply,
            source=source,
            new_clues=new_clues,
            new_entries=clue_entries + statement_entries,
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

    def _agent_reply(self, suspect: Suspect, message: str) -> tuple[str, list[str], ReplySource]:
        result = self._agents[suspect.id].respond(
            message,
            self.state.histories.get(suspect.id, []),
            self.state.suspect_states.get(suspect.id, SuspectState()),
            self.state.ledger.claims_of(suspect.id),
        )
        source: ReplySource = "llm" if result.parsed else "fallback"
        return result.reply.reply, result.reply.claims, source

    def _reveal(
        self, answer: CanonicalAnswer, suspect: Suspect
    ) -> tuple[list[ClueCard], list[NotebookEntry]]:
        """Add the answer's clues to the notebook; return the new cards and entries."""
        cards: list[ClueCard] = []
        entries: list[NotebookEntry] = []
        for clue_id in answer.reveals:
            clue = self.scenario.clue(clue_id)
            if self.state.notebook.add_clue(clue.id, clue.name, suspect_id=suspect.id):
                cards.append(ClueCard.from_clue(clue))
                entries.append(self.state.notebook.entries[-1])
        return cards, entries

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
