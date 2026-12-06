"""Suspect agent: builds the prompt from the suspect's own sheet and gets one JSON reply.

Knowledge is compartmentalised: the prompt only contains the public facts, the names and
roles of the other people, and this suspect's own sheet. The scenario's `truth` section and
the other suspects' sheets never reach the model.

Memory is rolling: the last `memory_turns` exchanges are sent verbatim, older ones only as
the list of questions asked. Facts from older turns are not lost, since they live in the
statement ledger, which is always injected. This costs no extra LLM call.
"""

import json
import logging
from functools import cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, Template
from pydantic import BaseModel, Field

from alibi.agents.reply import SuspectReply, parse_suspect_reply
from alibi.llm.base import ChatClient, ChatMessage
from alibi.scenarios.schema import Scenario, Suspect

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"
DEFAULT_MEMORY_TURNS = 6
MAX_LEDGER_CLAIMS = 40
MAX_EARLIER_QUESTIONS = 10
EARLIER_QUESTION_CHARS = 120
FALLBACK_REPLY = "I... I would rather not answer that right now, Inspector."
CORRECTION_NOTE = (
    "[Your previous answer was rejected: {reason}. Answer the same question again, in "
    "character, following every rule.]"
)


class Exchange(BaseModel):
    """One past question and the suspect's accepted answer."""

    player_message: str
    reply: str
    claims: list[str] = Field(default_factory=list)


class SuspectState(BaseModel):
    """Engine decisions that change what the suspect is allowed to say.

    Attributes:
        broken_lies: `about` ids of lies the engine has broken with evidence.
        revealed_secrets: `fact` texts of secrets the engine has unlocked.
    """

    broken_lies: frozenset[str] = frozenset()
    revealed_secrets: frozenset[str] = frozenset()


class AgentReply(BaseModel):
    """Result of one agent call."""

    reply: SuspectReply
    parsed: bool
    raw: str


@cache
def _template() -> Template:
    env = Environment(
        loader=FileSystemLoader(PROMPTS_DIR),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=False,
        autoescape=False,  # plain-text prompt, not HTML
    )
    return env.get_template("suspect_system.jinja")


def build_system_prompt(
    scenario: Scenario,
    suspect: Suspect,
    state: SuspectState,
    ledger_claims: list[str],
    earlier_questions: list[str],
    mood: str = "",
) -> str:
    """Render the system prompt of one suspect.

    Args:
        scenario: The scenario being played; only public parts and `suspect` are used.
        suspect: The suspect who answers.
        state: Lies broken and secrets revealed by the engine so far.
        ledger_claims: Claims this suspect already made, oldest first.
        earlier_questions: Player questions older than the verbatim memory window.
        mood: How the suspect feels right now (temper, accusations), set by the engine.
    """
    lies = suspect.lies
    secrets = suspect.secrets
    return _template().render(
        suspect=suspect,
        case=scenario.case,
        public_facts=scenario.public_facts,
        others=[s for s in scenario.suspects if s.id != suspect.id],
        knows=suspect.knows,
        timeline=[e for e in scenario.timeline if suspect.id in e.known_by],
        active_lies=[lie for lie in lies if lie.about not in state.broken_lies],
        admitted_lies=[lie for lie in lies if lie.about in state.broken_lies],
        admitted_secrets=[s.fact for s in secrets if s.fact in state.revealed_secrets],
        hidden_secrets=[s.fact for s in secrets if s.fact not in state.revealed_secrets],
        ledger=ledger_claims[-MAX_LEDGER_CLAIMS:],
        mood=mood,
        earlier_questions=[
            q[:EARLIER_QUESTION_CHARS] for q in earlier_questions[-MAX_EARLIER_QUESTIONS:]
        ],
    )


def build_messages(
    scenario: Scenario,
    suspect: Suspect,
    message: str,
    history: list[Exchange],
    state: SuspectState,
    ledger_claims: list[str],
    memory_turns: int = DEFAULT_MEMORY_TURNS,
    mood: str = "",
) -> list[ChatMessage]:
    """Assemble the full conversation sent to the model for one player message."""
    recent = history[-memory_turns:] if memory_turns > 0 else []
    older = history[: len(history) - len(recent)]
    system = build_system_prompt(
        scenario, suspect, state, ledger_claims, [e.player_message for e in older], mood
    )
    messages = [ChatMessage(role="system", content=system)]
    for exchange in recent:
        messages.append(ChatMessage(role="user", content=exchange.player_message))
        # Past answers are replayed in the output format to keep the model on it.
        answer = json.dumps({"reply": exchange.reply, "claims": exchange.claims})
        messages.append(ChatMessage(role="assistant", content=answer))
    messages.append(ChatMessage(role="user", content=message))
    return messages


class SuspectAgent:
    """Stateless agent for one suspect; the engine owns history, ledger and state."""

    def __init__(
        self,
        scenario: Scenario,
        suspect_id: str,
        client: ChatClient,
        memory_turns: int = DEFAULT_MEMORY_TURNS,
    ) -> None:
        """Create the agent.

        Raises:
            KeyError: If `suspect_id` is not in the scenario.
        """
        self.scenario = scenario
        self.suspect = scenario.suspect(suspect_id)
        self._client = client
        self._memory_turns = memory_turns

    def respond(
        self,
        message: str,
        history: list[Exchange],
        state: SuspectState,
        ledger_claims: list[str],
        correction: str | None = None,
        mood: str = "",
    ) -> AgentReply:
        """Get the suspect's reply with one LLM call in JSON mode.

        An unusable output is replaced by a neutral in-character line with no claims.

        Args:
            message: The player's message.
            history: Accepted past exchanges with this suspect.
            state: Lies broken and secrets revealed by the engine.
            ledger_claims: Claims this suspect already made.
            correction: Why the previous attempt was rejected, when regenerating.
            mood: How the suspect feels right now, set by the engine.
        """
        if correction is not None:
            message = f"{message}\n{CORRECTION_NOTE.format(reason=correction)}"
        messages = build_messages(
            self.scenario,
            self.suspect,
            message,
            history,
            state,
            ledger_claims,
            self._memory_turns,
            mood,
        )
        raw = self._client.chat(messages, json_mode=True)
        parsed = parse_suspect_reply(raw)
        if parsed is None:
            logger.warning("unparseable reply from suspect %s", self.suspect.id)
            return AgentReply(reply=SuspectReply(reply=FALLBACK_REPLY), parsed=False, raw=raw)
        return AgentReply(reply=parsed, parsed=True, raw=raw)
