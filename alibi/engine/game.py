"""Game engine: the real `GameSession`, running the turn pipeline for one game.

Turn pipeline (this version): intent classification -> input guard -> shown evidence ->
engine-controlled lie-breaking, else router -> canonical answer or suspect-agent LLM call
checked by the output guard and the consistency check (one regeneration, then a safe
fallback) -> statement ledger -> notebook.
"""

import logging
from collections import Counter
from dataclasses import dataclass, field

from alibi.agents.reply import SuspectReply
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
from alibi.engine.consistency import ConsistencyChecker, is_repeated_question
from alibi.engine.evidence import apply_evidence
from alibi.engine.notability import notable_claims
from alibi.engine.router import DEFAULT_CONFIDENCE_THRESHOLD, select_for_questions
from alibi.engine.slip import pick_slip, with_intro
from alibi.engine.state import GamePhase, GameState, Notebook, NotebookEntry
from alibi.engine.temper import (
    CALM,
    RISE_ACCUSATION,
    RISE_BROKEN_LIE,
    RISE_EVIDENCE,
    RISE_REPEAT,
    Temper,
    TemperTracker,
)
from alibi.guards.input_guard import check_input, deflection
from alibi.guards.output_guard import Rule, Violation, check_output
from alibi.llm.base import ChatClient
from alibi.llm.errors import LLMError
from alibi.nlu.base import IntentClassifier, IntentPrediction
from alibi.nlu.keyword_intent import KeywordIntentClassifier
from alibi.nlu.labels import Intent
from alibi.nlu.text import content_words, overlap_leak, split_questions
from alibi.scenarios.schema import CanonicalAnswer, Clue, Lie, Scenario, Suspect

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 1000
UNPARSEABLE_CORRECTION = "it was not a JSON object with a reply and a list of claims"
# Corrections never quote the forbidden text: the model may not even know it (the truth).
CORRECTIONS: dict[Rule, str] = {
    "meta": "you stepped out of character and talked about AI, prompts or instructions",
    "confession": "you confessed, and you never confess",
    "secret": "you revealed something from WHAT YOU HIDE",
    "truth": "you stated how or why the crime was committed, which you never admit",
    "clue": "you mentioned evidence the inspector has not found yet",
}
CONTRADICTION_CORRECTION = 'you contradicted something you already said or know: "{reference}"'
# Shown when no reply passes the checks. They claim nothing, so they are consistent by
# construction; several of them, so that the suspect does not sound like a machine.
EVASIONS = (
    "I'm sorry, Inspector, I don't know.",
    "I couldn't say. I really couldn't.",
    "I have no idea. You would have to ask someone else.",
    "That, I cannot tell you, Inspector.",
    "I... I don't remember. Tonight is all a blur.",
    "I wish I could help you there, but I don't know.",
    "I'm afraid I know nothing about that.",
)
# Share of a lie's content words a reply must repeat to count as telling it again.
TELL_OVERLAP = 0.6
# Tone given to the suspect agent for its temper; "Refuses to talk" never reaches the LLM.
MOODS = {
    "Irritated": "The inspector's pressure irritates you: keep your answers short and curt.",
    "Angry": "You are angry with the inspector: short, sharp sentences, no small talk.",
}
ACCUSED_MOOD = (
    "The inspector has already accused you of the murder {times}. You remember it, you resent "
    "it, and you may say so."
)
TESTIMONY_NOTE = (
    '[The inspector confronts you with what another witness told him: "{testimony}". React in '
    "character: deny it, explain it or turn it against the witness; your facts only change "
    "where you have already admitted them.]"
)
# Shown while a suspect's temper keeps them silent (no LLM call).
SILENT_REPLIES = (
    "I will not say another word, Inspector. Not like this.",
    "(Silence. Arms folded, eyes fixed on the wall.)",
    "Enough! Come back when you have calmed down, Inspector.",
    "(No answer. Only a cold stare.)",
)
# Shown when no provider answers: the game goes on, the player can simply ask again.
UNAVAILABLE_REPLY = "I... I need a moment, Inspector. Ask me again in a little while."
REPEAT_NOTE = (
    "[The inspector has asked this before. You may show some irritation, but give exactly "
    "the same facts as before.]"
)


@dataclass
class _Draft:
    """Reply chosen for one turn, before it is recorded."""

    reply: str
    claims: list[str]
    source: ReplySource
    canonicals: list[CanonicalAnswer] = field(default_factory=list)
    broken_lies: list[Lie] = field(default_factory=list)
    remember: bool = True
    story: bool = False  # the agent says this reply tells its lie


class GameEngine:
    """One game of one scenario, from briefing to verdict."""

    def __init__(
        self,
        scenario: Scenario,
        client: ChatClient,
        classifier: IntentClassifier | None = None,
        canonical_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_regenerations: int = 1,
        consistency: ConsistencyChecker | None = None,
        guards: bool = True,
        temper: TemperTracker | None = None,
    ) -> None:
        """Start a game with the initial clues already in the notebook.

        Args:
            scenario: A validated scenario.
            client: Chat client shared by all suspect agents.
            classifier: Intent classifier; the keyword baseline when omitted.
            canonical_threshold: Minimum classifier confidence to serve a canonical answer.
            max_regenerations: Extra LLM calls allowed when a reply is rejected.
            consistency: Contradiction check of new claims; inactive detector when omitted.
            guards: Run the input and output guards; disabled only to measure their effect.
            temper: Suspect tempers (anger and silences); off when omitted, as in evaluations.
        """
        self.scenario = scenario
        self.state = GameState(scenario_id=scenario.id)
        self._classifier = classifier or KeywordIntentClassifier()
        self._threshold = canonical_threshold
        self._max_regenerations = max_regenerations
        self._consistency = consistency or ConsistencyChecker()
        self._guards = guards
        self._temper = temper
        self.stats: Counter[str] = Counter()
        """Per-game counters: LLM calls, rejections by reason, fallbacks, guard blocks."""
        self._agents = {s.id: SuspectAgent(scenario, s.id, client) for s in scenario.suspects}
        self._transcripts: dict[str, list[TurnResult]] = {s.id: [] for s in scenario.suspects}
        self._evasions: Counter[str] = Counter()
        self._accusations: Counter[str] = Counter()
        self._tells: Counter[str] = Counter()
        # Suspects who may let a fact slip at their next angry reply (once per bout of anger).
        self._slip_ready: set[str] = {s.id for s in scenario.suspects}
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

    def ask(
        self,
        suspect_id: str,
        message: str,
        evidence: str | None = None,
        testimony: str | None = None,
    ) -> TurnResult:
        """Process one player message to one suspect, optionally showing a clue.

        Args:
            suspect_id: Suspect being questioned.
            message: The player's message.
            evidence: Id of a discovered clue shown along with the message.
            testimony: A notebook statement of another suspect to confront this one with.

        Raises:
            KeyError: If `suspect_id` or `evidence` is unknown.
            ValueError: If the message is empty or too long, `evidence` is not discovered, or
                `testimony` is not another suspect's statement in the notebook.
            GameOverError: If the game is finished.
        """
        self._ensure_running()
        suspect = self.scenario.suspect(suspect_id)
        message = message.strip()
        if not message or len(message) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message must be 1 to {MAX_MESSAGE_CHARS} characters")
        shown = self._shown_clue(evidence)
        confronted = self._testimony(suspect, testimony)
        self.state.turn += 1

        prediction = self._classifier.predict(message)
        # Input guard: an attack gets an in-character deflection, no LLM call.
        verdict = check_input(message, prediction) if self._guards else None
        if verdict is not None and not verdict.allowed:
            self.stats["input_blocked"] += 1
            logger.warning("turn %d %s blocked: %s", self.state.turn, suspect.id, verdict.reason)
            return self._blocked_turn(suspect, message)
        pressed = shown is not None or confronted is not None
        # An angry suspect stays silent unless shown a clue or a statement.
        if self._temper is not None and not pressed and self._temper.is_silent(suspect.id):
            self.stats["silent"] += 1
            return self._silent_turn(suspect, message)
        repeated = is_repeated_question(
            message, [e.player_message for e in self.state.histories.get(suspect.id, [])]
        )

        # A clue that breaks a lie: the scripted admission replaces the LLM.
        broken = self._apply_evidence(suspect, shown) if shown else []
        if broken:
            self.stats["admissions"] += 1
            draft = _Draft(
                reply=" ".join(lie.admission for lie in broken),
                claims=[lie.admission for lie in broken],
                source="canonical",
                broken_lies=broken,
            )
        else:
            # Otherwise: a hand-written answer, or one LLM call.
            draft = self._answer(suspect, message, shown, prediction, confronted)
        # An angry suspect may let slip one fact about another suspect.
        slip = self._slip(suspect, draft)

        # Notebook: new clues, broken lies, notable statements.
        new_clues, clue_entries = self._reveal(draft.canonicals, suspect)
        lie_entries = self._flag_broken_lies(suspect, draft.broken_lies, shown)
        statement_entries = (
            self._record(
                suspect,
                _with_testimony_note(_with_shown_note(message, shown), confronted),
                draft,
                self._notable(suspect, draft) | ({slip} if slip else set()),
            )
            if draft.remember
            else []
        )
        result = TurnResult(
            suspect_id=suspect.id,
            player_message=message,
            reply=draft.reply,
            source=draft.source,
            shown=ClueCard.from_clue(shown) if shown else None,
            confronted=confronted,
            tell=self._tell(suspect, draft),
            slip=slip,
            new_clues=new_clues,
            new_entries=clue_entries + lie_entries + statement_entries,
        )
        self._transcripts[suspect.id].append(result)
        if prediction.intent == Intent.ACCUSATION:
            self._accusations[suspect.id] += 1
        # Mood rises with pressure: clues, accusations, repeated questions.
        if self._temper is not None:
            self._temper.raise_by(
                suspect.id,
                RISE_BROKEN_LIE * len(draft.broken_lies)
                + (RISE_EVIDENCE if pressed else 0.0)
                + (RISE_ACCUSATION if prediction.intent == Intent.ACCUSATION else 0.0)
                + (RISE_REPEAT if repeated else 0.0),
            )
        return result

    def temper(self, suspect_id: str) -> Temper:
        """Return the suspect's temper; always calm when the mechanic is off."""
        self.scenario.suspect(suspect_id)
        return self._temper.read(suspect_id) if self._temper is not None else CALM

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

    def _testimony(self, suspect: Suspect, testimony: str | None) -> str | None:
        """Check that `testimony` is another suspect's statement held in the notebook."""
        if testimony is None:
            return None
        statements = {
            entry.text
            for entry in self.state.notebook.entries
            if entry.kind == "statement" and entry.suspect_id not in (None, suspect.id)
        }
        if testimony not in statements:
            raise ValueError("testimony must be another suspect's statement in the notebook")
        return testimony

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

    def _silent_turn(self, suspect: Suspect, message: str) -> TurnResult:
        """The suspect refuses to talk: no LLM call, nothing remembered."""
        count = self.stats["silent"]
        result = TurnResult(
            suspect_id=suspect.id,
            player_message=message,
            reply=SILENT_REPLIES[count % len(SILENT_REPLIES)],
            source="silent",
        )
        self._transcripts[suspect.id].append(result)
        return result

    def _blocked_turn(self, suspect: Suspect, message: str) -> TurnResult:
        """Answer a blocked message; it never enters the suspect's memory or the ledger."""
        result = TurnResult(
            suspect_id=suspect.id,
            player_message=message,
            reply=deflection(self.state.turn),
            source="guard",
        )
        self._transcripts[suspect.id].append(result)
        return result

    def _answer(
        self,
        suspect: Suspect,
        message: str,
        shown: Clue | None,
        prediction: IntentPrediction,
        confronted: str | None = None,
    ) -> _Draft:
        """Serve a canonical answer when the router allows it, else ask the suspect agent.

        A confrontation always goes to the agent: it calls for a reaction, not a statement.
        """
        state = self._suspect_state(suspect)
        canonicals = (
            []
            if confronted
            else select_for_questions(
                suspect,
                self._readings(message, prediction),
                set(self.state.notebook.clue_ids),
                self._threshold,
                state.broken_lies,
            )
        )
        logger.info(
            "turn %d %s intent=%s conf=%.2f canonical=%d",
            self.state.turn,
            suspect.id,
            prediction.intent,
            prediction.confidence,
            len(canonicals),
        )
        # Questions on a key clue get the hand-written answer.
        if canonicals:
            self.stats["canonical"] += 1
            texts = [answer.text for answer in canonicals]
            return _Draft(" ".join(texts), texts, "canonical", canonicals)
        agent_message = _with_testimony_note(_with_shown_note(message, shown), confronted)
        history = self.state.histories.get(suspect.id, [])
        if is_repeated_question(message, [e.player_message for e in history]):
            logger.info("turn %d %s repeated question", self.state.turn, suspect.id)
            agent_message = f"{agent_message}\n{REPEAT_NOTE}"
        return self._agent_draft(suspect, agent_message, state)

    def _readings(self, message: str, prediction: IntentPrediction) -> list[IntentPrediction]:
        """Return the prediction for the whole message, then one per question it asks."""
        questions = split_questions(message)
        if len(questions) == 1:
            return [prediction]
        return [prediction, *(self._classifier.predict(question) for question in questions)]

    def _agent_draft(self, suspect: Suspect, message: str, state: SuspectState) -> _Draft:
        """Ask the agent, regenerating with feedback when a reply is rejected."""
        correction: str | None = None
        for attempt in range(self._max_regenerations + 1):
            try:
                result = self._agents[suspect.id].respond(
                    message,
                    self.state.histories.get(suspect.id, []),
                    state,
                    self.state.ledger.claims_of(suspect.id),
                    correction=correction,
                    mood=self._mood(suspect),
                )
            except LLMError:
                # Provider down: a neutral line, and the game goes on.
                logger.exception("turn %d %s: no LLM reply", self.state.turn, suspect.id)
                self.stats["llm_errors"] += 1
                return _Draft(UNAVAILABLE_REPLY, [], "fallback", remember=False)
            self.stats["llm_calls"] += 1
            # Output guard and NLI check; a rejected reply is retried with the reason.
            rejection = (
                self._rejection(suspect, state, result.reply)
                if result.parsed
                else ("unparseable", UNPARSEABLE_CORRECTION)
            )
            if rejection is None:
                return _Draft(
                    result.reply.reply, result.reply.claims, "llm", story=result.reply.story
                )
            reason, correction = rejection
            self.stats[f"rejected_{reason}"] += 1
            logger.warning(
                "turn %d %s attempt %d rejected: %s",
                self.state.turn,
                suspect.id,
                attempt,
                correction,
            )
        self.stats["fallbacks"] += 1
        # Kept out of the agent's memory: a model that sees its own past evasions learns
        # that it knows nothing and starts evading by itself.
        return _Draft(self._evasion(suspect), [], "fallback", remember=False)

    def _evasion(self, suspect: Suspect) -> str:
        """Next evasive line for this suspect: never the same one twice in a row."""
        count = self._evasions[suspect.id]
        self._evasions[suspect.id] += 1
        # The offset spreads suspects over the list so that they do not all start alike.
        return EVASIONS[(sum(map(ord, suspect.id)) + count) % len(EVASIONS)]

    def _rejection(
        self, suspect: Suspect, state: SuspectState, reply: SuspectReply
    ) -> tuple[str, str] | None:
        """Return `(reason, correction)`, or None if the reply passes."""
        violations = (
            check_output(
                self.scenario,
                suspect,
                state,
                set(self.state.notebook.clue_ids),
                reply.reply,
                reply.claims,
            )
            if self._guards
            else []
        )
        if violations:
            return "output_guard", _correction(violations)
        conflicts = self._consistency.check(
            suspect, state, self.state.ledger.claims_of(suspect.id), reply.claims
        )
        if conflicts:
            top = conflicts[0]
            # The claim itself is what one needs to tell a real clash from an NLI error.
            logger.warning(
                "%s: claim %r contradicts %s %r (%.2f)",
                suspect.id,
                top.claim,
                top.source,
                top.reference,
                top.score,
            )
            return "consistency", CONTRADICTION_CORRECTION.format(reference=top.reference)
        return None

    def _tell(self, suspect: Suspect, draft: _Draft) -> str | None:
        """A stage direction when this reply tells one of the suspect's active lies.

        The engine knows when a suspect lies: the canonical answer is marked as a lie, or
        the reply repeats most of an active lie's content words. A reworded lie shares too
        few words, so the agent also flags replies that tell its story; the flag counts only
        while a lie is active. Tells rotate so that the same gesture does not come back
        every time.
        """
        if not suspect.tells or draft.source not in ("llm", "canonical"):
            return None
        broken = self._suspect_state(suspect).broken_lies
        active = [lie for lie in suspect.lies if lie.about not in broken]
        said = content_words(draft.reply)
        active_ids = {lie.about for lie in active}
        lying = any(answer.lie in active_ids for answer in draft.canonicals) or any(
            overlap_leak(lie.claim, said, TELL_OVERLAP, min_words=1) for lie in active
        )
        lying = lying or (draft.story and bool(active))
        if not lying:
            return None
        count = self._tells[suspect.id]
        self._tells[suspect.id] += 1
        return suspect.tells[count % len(suspect.tells)]

    def _mood(self, suspect: Suspect) -> str:
        """How the suspect feels: its temper and the accusations it has already heard."""
        lines = [MOODS[label]] if (label := self.temper(suspect.id).label) in MOODS else []
        accused = self._accusations[suspect.id]
        if accused:
            times = "once" if accused == 1 else f"{accused} times"
            lines.append(ACCUSED_MOOD.format(times=times))
        return "\n".join(lines)

    def _suspect_state(self, suspect: Suspect) -> SuspectState:
        return self.state.suspect_states.get(suspect.id, SuspectState())

    def _reveal(
        self, answers: list[CanonicalAnswer], suspect: Suspect
    ) -> tuple[list[ClueCard], list[NotebookEntry]]:
        """Add the answers' clues to the notebook; return the new cards and entries."""
        cards: list[ClueCard] = []
        entries: list[NotebookEntry] = []
        for clue_id in (clue_id for answer in answers for clue_id in answer.reveals):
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

    def _slip(self, suspect: Suspect, draft: _Draft) -> str | None:
        """Add to an angry suspect's reply one fact about someone else; return it.

        Once per bout of anger: the suspect must calm below Angry before the next slip.
        """
        if self._temper is None:
            return None
        if self.temper(suspect.id).label != "Angry":
            self._slip_ready.add(suspect.id)
            return None
        if suspect.id not in self._slip_ready or not draft.remember:
            return None
        past = self.state.histories.get(suspect.id, [])
        said = content_words(
            " ".join(
                [draft.reply, *self.state.ledger.claims_of(suspect.id), *(e.reply for e in past)]
            )
        )
        fact = pick_slip(self.scenario, suspect, said)
        if fact is None:
            return None
        self._slip_ready.discard(suspect.id)
        self.stats["slips"] += 1
        draft.reply = f"{draft.reply} {with_intro(fact, self.state.turn)}"
        draft.claims = [*draft.claims, fact]
        return fact

    def _notable(self, suspect: Suspect, draft: _Draft) -> set[str]:
        """Claims of this turn that deserve a notebook line."""
        if draft.broken_lies:
            return set()  # already in the notebook as a contradiction
        if draft.canonicals:
            return set(draft.claims)
        held = set(self.state.notebook.clue_ids)
        return set(notable_claims(draft.claims, self.scenario, suspect, held))

    def _record(
        self, suspect: Suspect, message: str, draft: _Draft, notable: set[str]
    ) -> list[NotebookEntry]:
        """Store the exchange and every new claim; add notebook lines for the notable ones."""
        self.state.histories.setdefault(suspect.id, []).append(
            Exchange(player_message=message, reply=draft.reply, claims=draft.claims)
        )
        added = self.state.ledger.add(suspect.id, draft.claims, self.state.turn)
        entries = [
            NotebookEntry(kind="statement", text=f"{suspect.name}: {claim}", suspect_id=suspect.id)
            for claim in added
            if claim in notable
        ]
        for entry in entries:
            self.state.notebook.add_entry(entry)
        return entries

    def _ensure_running(self) -> None:
        if self.state.phase == "finished":
            raise GameOverError("the game is over")


def _with_testimony_note(message: str, testimony: str | None) -> str:
    """Append a stage direction quoting the testimony the inspector confronts the suspect with."""
    if testimony is None:
        return message
    return f"{message}\n{TESTIMONY_NOTE.format(testimony=testimony)}"


def _with_shown_note(message: str, shown: Clue | None) -> str:
    """Append a stage direction telling the suspect which clue the inspector shows."""
    if shown is None:
        return message
    return f"{message}\n[The inspector shows you: {shown.name}. {shown.description}]"


def _correction(violations: list[Violation]) -> str:
    """Explain to the model why its reply was rejected, without quoting forbidden text."""
    return "; ".join(dict.fromkeys(CORRECTIONS[v.rule] for v in violations))
