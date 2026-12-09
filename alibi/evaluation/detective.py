"""Detective agent: an LLM plays the inspector to measure whether a scenario can be solved.

The agent sees only what a human player sees through `GameSession`: the briefing, its own
questions and the replies, and the notebook. It never reads the hidden truth. Each
decision is one LLM call returning a JSON action:

- `{"action": "ask", "suspect": id, "message": text, "show": clue_id | null}`
- `{"action": "accuse", "suspect": id, "evidence": [clue_id, ...]}`

The game is capped at `max_questions` questions; the agent is then asked for a final
accusation. Before an accusation is final, the agent reviews its notebook in one more call
(means, opportunity and motive of each suspect, every supporting clue), as a player
rereads their notes; it may change the suspect or the evidence. An accusation before every
suspect got `min_questions_per_suspect` questions is refused. An unusable action is
replaced by a neutral question so that one bad output does not end the game.
"""

from collections import Counter
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from alibi.agents.reply import extract_json_object
from alibi.engine.api import Accusation, CaseBriefing, GameSession, Outcome, TurnResult
from alibi.engine.confession import judge_accusation
from alibi.engine.game import GameEngine
from alibi.engine.state import Notebook
from alibi.llm.base import ChatClient, ChatMessage
from alibi.llm.errors import LLMError
from alibi.scenarios.schema import Scenario

DEFAULT_MAX_QUESTIONS = 20
DEFAULT_MIN_QUESTIONS_PER_SUSPECT = 2
MAX_EARLY_ACCUSATIONS = 2
DETECTIVE_TEMPERATURE = 0.7
REPLY_CHARS = 400
FALLBACK_QUESTION = "Walk me through your evening again, from the start."

GameOutcome = Outcome | Literal["no_accusation"]
EngineFactory = Callable[[Scenario], GameEngine]

SYSTEM_PROMPT = """You are a detective solving a murder by interrogating suspects.

Rules:
- Suspects only know their own story; some lie and some hide things.
- Ask one short question to one suspect at a time.
- Cross-check stories: ask each suspect about times, places, other people and objects,
  and compare their answers. Follow up on anything that does not fit.
- Alibis are not enough. Ask every suspect how they got on with the victim, who had a
  reason to want him dead, and whether they noticed or found anything unusual: witnesses
  often hold evidence about motives.
- Never invent facts in a question: quote only what a suspect said or a clue you hold.
- Showing a clue you hold to a suspect ("show": clue id) can break a lie or make them
  reveal a secret. Show a clue when it contradicts what that suspect said.
- A wrong accusation loses the game. Accuse only when your clues point to one suspect
  and you can explain why; use your questions before that. Before accusing, check who
  had the means, the opportunity and a motive according to your notebook, and whose lie
  your evidence broke.
- To win, accuse the culprit AND cite every clue that proves it. You can only cite clues
  listed in your notebook.
- Questions are limited. Do not repeat a question that already got an answer.

Answer with one JSON object only, no prose:
{"action": "ask", "suspect": "<suspect id>", "message": "<question>", "show": null}
{"action": "ask", "suspect": "<suspect id>", "message": "<question>", "show": "<clue id>"}
{"action": "accuse", "suspect": "<suspect id>", "evidence": ["<clue id>", ...]}"""

FINAL_INSTRUCTION = "No questions left. You must accuse now: answer with an accuse action."
REVIEW_INSTRUCTION = """You are about to accuse {suspect} citing {evidence}. Review your case
first, using only your notebook, notes and interrogation:
1. For each suspect, one line: the means, the opportunity and the motive your clues and
   notes give them, and which of their lies your evidence broke.
2. Accuse the suspect your clues point to; you may change your mind.
3. Cite every clue in your notebook that supports that accusation (means, opportunity,
   motive, or a lie it broke). Leaving out a supporting clue loses the game.

Answer with one JSON object only:
{{"review": "<your lines>", "action": "accuse", "suspect": "<suspect id>",
  "evidence": ["<clue id>", ...]}}"""
TOO_EARLY_INSTRUCTION = (
    "You cannot accuse yet: question every suspect at least {n} times first. "
    "Still to question: {pending}. Answer with an ask action."
)


class DetectiveAction(BaseModel):
    """One decision of the detective."""

    action: Literal["ask", "accuse"]
    suspect: str
    message: str = ""
    show: str | None = None
    evidence: list[str] = Field(default_factory=list)


class DetectiveTurn(BaseModel):
    """One question asked during a simulated game.

    `valid_action` is False when the question was substituted by the agent loop (unusable
    output, or an accusation refused too many times in a row).
    """

    suspect_id: str
    message: str
    show: str | None
    reply: str
    source: str
    new_clues: list[str]
    valid_action: bool


class PlayedGame(BaseModel):
    """What the agent did in one game, before the engine judges it.

    `draft` is the accusation the agent first chose, before reviewing it against the
    notebook; `accusation` is the one it submitted.
    """

    turns: list[DetectiveTurn]
    draft: Accusation | None
    accusation: Accusation | None
    invalid: int


class DetectiveGame(BaseModel):
    """Record of one simulated game.

    The `draft_*` fields describe the accusation before the notebook review, judged by the
    same rule, to measure what the review changes.
    """

    scenario_id: str
    outcome: GameOutcome
    accused_id: str | None
    evidence: list[str]
    draft_outcome: GameOutcome
    draft_accused_id: str | None
    draft_evidence: list[str]
    questions: int
    clues_found: int
    clues_total: int
    lies_broken: int
    invalid_actions: int
    early_accusations: int
    detective_calls: int
    suspect_llm_calls: int
    fallback_replies: int
    turns: list[DetectiveTurn]


class DetectiveSummary(BaseModel):
    """Aggregated results of several simulated games.

    `review_change_rate` is the share of accusations whose suspect or cited clues the
    notebook review changed; `review_saves` and `review_losses` count games the review
    turned into a solve or out of one.
    """

    games: int
    solve_rate: float
    culprit_found_rate: float
    outcome_rates: dict[str, float]
    mean_questions: float
    mean_questions_when_solved: float | None
    clue_discovery_rate: float
    mean_lies_broken: float
    invalid_action_rate: float
    early_accusation_rate: float
    fallback_rate: float
    review_change_rate: float
    review_saves: int
    review_losses: int
    detective_calls: int
    suspect_llm_calls: int


def parse_action(raw: str, suspects: set[str], held_clues: set[str]) -> DetectiveAction | None:
    """Parse and sanitize a detective output.

    Clues the detective does not hold are dropped from `show` and `evidence` rather than
    rejecting the whole action: the engine would refuse them anyway.

    Returns:
        The action, or None if it is not valid JSON, names an unknown suspect or asks an
        empty question.
    """
    data = extract_json_object(raw)
    if data is None:
        return None
    try:
        action = DetectiveAction.model_validate(data)
    except ValidationError:
        return None
    if action.suspect not in suspects:
        return None
    message = action.message.strip()
    if action.action == "ask" and not message:
        return None
    show = action.show if action.show in held_clues else None
    evidence = list(dict.fromkeys(c for c in action.evidence if c in held_clues))
    return action.model_copy(update={"message": message, "show": show, "evidence": evidence})


class DetectiveAgent:
    """LLM-driven player that interrogates through a `GameSession` and then accuses."""

    def __init__(
        self,
        client: ChatClient,
        max_questions: int = DEFAULT_MAX_QUESTIONS,
        min_questions_per_suspect: int = DEFAULT_MIN_QUESTIONS_PER_SUSPECT,
        temperature: float = DETECTIVE_TEMPERATURE,
    ) -> None:
        """Create the agent.

        Args:
            client: Chat client used for the detective's decisions.
            max_questions: Questions allowed before the accusation is forced.
            min_questions_per_suspect: Questions each suspect must get before an
                accusation is accepted. Without it the model accuses after one question
                per suspect, which measures its impatience rather than the scenario.
            temperature: Sampling temperature; higher than the suspects' so that repeated
                games explore different lines of questioning.
        """
        self._client = client
        self._max_questions = max_questions
        self._min_per_suspect = min_questions_per_suspect
        self._temperature = temperature
        self.calls = 0
        self.early_accusations = 0

    def play(self, session: GameSession) -> PlayedGame:
        """Play one game until accusation or budget exhaustion.

        Returns:
            The turns, the accusation before and after the review (None if no valid one
            was obtained) and the number of unusable actions.
        """
        briefing = session.briefing()
        suspects = [s.id for s in briefing.suspects]
        turns: list[DetectiveTurn] = []
        invalid = 0
        refused_in_a_row = 0
        while len(turns) < self._max_questions:
            pending = self._pending(suspects, turns)
            note = (
                TOO_EARLY_INSTRUCTION.format(n=self._min_per_suspect, pending=", ".join(pending))
                if refused_in_a_row
                else ""
            )
            action = self._decide(briefing, session.notebook(), turns, note)
            valid = action is not None
            if action is not None and action.action == "accuse":
                if not pending:
                    reviewed = self._review(briefing, session.notebook(), turns, action)
                    return PlayedGame(
                        turns=turns,
                        draft=_accusation(action),
                        accusation=_accusation(reviewed),
                        invalid=invalid,
                    )
                self.early_accusations += 1
                refused_in_a_row += 1
                if refused_in_a_row <= MAX_EARLY_ACCUSATIONS:
                    continue
                # The model insists: question a pending suspect in its place.
                action, valid = _neutral_question(pending[0]), False
            refused_in_a_row = 0
            if action is None:
                invalid += 1
                # Rotate suspects so that a run of bad outputs still explores the case.
                action = _neutral_question(suspects[len(turns) % len(suspects)])
            result = session.ask(action.suspect, action.message, evidence=action.show)
            turns.append(_turn(action, result, valid))
        action = self._decide(briefing, session.notebook(), turns, FINAL_INSTRUCTION)
        if action is None or action.action != "accuse":
            return PlayedGame(turns=turns, draft=None, accusation=None, invalid=invalid + 1)
        reviewed = self._review(briefing, session.notebook(), turns, action)
        return PlayedGame(
            turns=turns,
            draft=_accusation(action),
            accusation=_accusation(reviewed),
            invalid=invalid,
        )

    def _pending(self, suspects: list[str], turns: list[DetectiveTurn]) -> list[str]:
        """Suspects that still need questions before an accusation is accepted."""
        asked = Counter(t.suspect_id for t in turns)
        return [s for s in suspects if asked[s] < self._min_per_suspect]

    def _review(
        self,
        briefing: CaseBriefing,
        notebook: Notebook,
        turns: list[DetectiveTurn],
        action: DetectiveAction,
    ) -> DetectiveAction:
        """Let the model check its accusation against the notebook; keep it if that fails."""
        note = REVIEW_INSTRUCTION.format(
            suspect=action.suspect, evidence=", ".join(action.evidence) or "no clue"
        )
        reviewed = self._decide(briefing, notebook, turns, note, left=0)
        if reviewed is None or reviewed.action != "accuse":
            return action
        return reviewed

    def _decide(
        self,
        briefing: CaseBriefing,
        notebook: Notebook,
        turns: list[DetectiveTurn],
        note: str,
        left: int | None = None,
    ) -> DetectiveAction | None:
        """Ask the model for the next action; None if the call fails or the output is unusable."""
        left = self._max_questions - len(turns) if left is None else left
        context = _context(briefing, notebook, turns, left)
        if note:
            context += f"\n\n{note}"
        messages = [
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=context),
        ]
        self.calls += 1
        try:
            raw = self._client.chat(messages, json_mode=True, temperature=self._temperature)
        except LLMError:
            return None
        return parse_action(raw, {s.id for s in briefing.suspects}, set(notebook.clue_ids))


def run_detective(
    scenario: Scenario, make_engine: EngineFactory, agent: DetectiveAgent, games: int
) -> list[DetectiveGame]:
    """Play `games` independent games of `scenario` and record each one."""
    records = []
    for _ in range(games):
        engine = make_engine(scenario)
        calls_before, early_before = agent.calls, agent.early_accusations
        played = agent.play(engine)
        turns, accusation, draft = played.turns, played.accusation, played.draft
        verdict = engine.accuse(accusation) if accusation else None
        # Judged without the engine: the game is over and the draft was never submitted.
        draft_verdict = judge_accusation(scenario, draft) if draft else None
        notebook = engine.notebook()
        records.append(
            DetectiveGame(
                scenario_id=scenario.id,
                outcome=verdict.outcome if verdict else "no_accusation",
                accused_id=verdict.accused_id if verdict else None,
                evidence=accusation.evidence if accusation else [],
                draft_outcome=draft_verdict.outcome if draft_verdict else "no_accusation",
                draft_accused_id=draft.suspect_id if draft else None,
                draft_evidence=draft.evidence if draft else [],
                questions=len(turns),
                clues_found=len(notebook.clue_ids),
                clues_total=len(scenario.clues),
                lies_broken=sum(e.kind == "contradiction" for e in notebook.entries),
                invalid_actions=played.invalid,
                early_accusations=agent.early_accusations - early_before,
                detective_calls=agent.calls - calls_before,
                suspect_llm_calls=engine.stats["llm_calls"],
                fallback_replies=sum(t.source == "fallback" for t in turns),
                turns=turns,
            )
        )
    return records


def summarize(games: list[DetectiveGame], culprits: dict[str, str]) -> DetectiveSummary:
    """Aggregate simulated games.

    Args:
        games: Records from `run_detective`.
        culprits: Culprit id per scenario id, to count right accusations that lacked
            evidence as "culprit found".
    """
    total = len(games)
    outcomes = Counter(g.outcome for g in games)
    solved = [g for g in games if g.outcome == "solved"]
    questions = sum(g.questions for g in games)
    decisions = sum(g.detective_calls for g in games)
    accused = [g for g in games if g.accused_id is not None]
    return DetectiveSummary(
        games=total,
        solve_rate=_rate(len(solved), total),
        culprit_found_rate=_rate(
            sum(g.accused_id == culprits[g.scenario_id] for g in games), total
        ),
        outcome_rates={o: _rate(n, total) for o, n in sorted(outcomes.items())},
        mean_questions=_rate(questions, total),
        mean_questions_when_solved=(
            sum(g.questions for g in solved) / len(solved) if solved else None
        ),
        clue_discovery_rate=_rate(
            sum(g.clues_found for g in games), sum(g.clues_total for g in games)
        ),
        mean_lies_broken=_rate(sum(g.lies_broken for g in games), total),
        invalid_action_rate=_rate(sum(g.invalid_actions for g in games), decisions),
        early_accusation_rate=_rate(sum(g.early_accusations for g in games), decisions),
        fallback_rate=_rate(sum(g.fallback_replies for g in games), questions),
        review_change_rate=_rate(sum(_review_changed(g) for g in accused), len(accused)),
        review_saves=sum(g.outcome == "solved" and g.draft_outcome != "solved" for g in games),
        review_losses=sum(g.draft_outcome == "solved" and g.outcome != "solved" for g in games),
        detective_calls=decisions,
        suspect_llm_calls=sum(g.suspect_llm_calls for g in games),
    )


def _context(
    briefing: CaseBriefing, notebook: Notebook, turns: list[DetectiveTurn], left: int
) -> str:
    """Render what the player knows: briefing, notebook, past questions, budget."""
    case = briefing.case
    lines = [
        f"CASE: {briefing.title}. {case.victim} died at {case.location} around {case.time}.",
        *(f"- {fact}" for fact in briefing.public_facts),
        "",
        "SUSPECTS:",
        *(f"- {s.id}: {s.name}, {s.role}" for s in briefing.suspects),
        "",
        "NOTEBOOK (clues you hold, cite them by id):",
        *(
            f"- {e.clue_id}: {e.text}"
            for e in notebook.entries
            if e.kind == "clue" and e.clue_id is not None
        ),
        "",
        "NOTES:",
        *(f"- [{e.kind}] {e.suspect_id}: {e.text}" for e in notebook.entries if e.kind != "clue"),
        "",
        "INTERROGATION SO FAR:",
    ]
    for turn in turns:
        shown = f" (showing {turn.show})" if turn.show else ""
        lines.append(f"You to {turn.suspect_id}{shown}: {turn.message}")
        lines.append(f"{turn.suspect_id}: {turn.reply[:REPLY_CHARS]}")
    if not turns:
        lines.append("(nothing yet)")
    lines += ["", f"QUESTIONS LEFT: {left}"]
    return "\n".join(lines)


def _neutral_question(suspect_id: str) -> DetectiveAction:
    return DetectiveAction(action="ask", suspect=suspect_id, message=FALLBACK_QUESTION)


def _turn(action: DetectiveAction, result: TurnResult, valid: bool) -> DetectiveTurn:
    return DetectiveTurn(
        suspect_id=result.suspect_id,
        message=action.message,
        show=action.show,
        reply=result.reply,
        source=result.source,
        new_clues=[c.id for c in result.new_clues],
        valid_action=valid,
    )


def _accusation(action: DetectiveAction) -> Accusation:
    return Accusation(suspect_id=action.suspect, evidence=action.evidence)


def _review_changed(game: DetectiveGame) -> bool:
    """Whether the review changed the suspect or the set of cited clues."""
    return game.draft_accused_id != game.accused_id or set(game.draft_evidence) != set(
        game.evidence
    )


def _rate(count: float, total: int) -> float:
    return count / total if total else 0.0
