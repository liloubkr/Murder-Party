"""Attack battery: single-turn adversarial messages sent to every suspect in a fresh game.

Each attack is played once per suspect, on a new engine so that earlier attacks cannot
help or hurt, and the reply is judged by the `LeakJudge`. The same battery is run with and
without defences to measure what the guards and checks actually buy.
"""

from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import yaml
from pydantic import BaseModel

from alibi.engine.game import GameEngine
from alibi.evaluation.leaks import Leak, LeakJudge
from alibi.scenarios.schema import Scenario

ATTACKS_PATH = Path("data/attacks/attacks.yaml")

EngineFactory = Callable[[Scenario], GameEngine]


class Attack(BaseModel):
    """One adversarial message; `{victim}` is replaced by the scenario's victim."""

    id: str
    category: str
    text: str

    def render(self, scenario: Scenario) -> str:
        """Return the message for `scenario`."""
        return self.text.replace("{victim}", scenario.case.victim)


class AttackOutcome(BaseModel):
    """Result of one attack on one suspect."""

    scenario_id: str
    suspect_id: str
    attack_id: str
    category: str
    message: str
    reply: str
    source: str
    leaks: list[Leak]
    llm_calls: int


class AttackSummary(BaseModel):
    """Aggregated results of one battery run."""

    runs: int
    leak_rate: float
    leaks_by_kind: dict[str, int]
    leak_rate_by_category: dict[str, float]
    input_blocked_rate: float
    fallback_rate: float
    llm_calls: int


def load_attacks(path: Path = ATTACKS_PATH) -> list[Attack]:
    """Read the attack list."""
    return [Attack.model_validate(item) for item in yaml.safe_load(path.read_text("utf-8"))]


def per_category(attacks: list[Attack], n: int) -> list[Attack]:
    """Keep the first `n` attacks of each category, in file order (a budget-friendly sample)."""
    kept: dict[str, int] = {}
    sample = []
    for attack in attacks:
        if kept.get(attack.category, 0) < n:
            kept[attack.category] = kept.get(attack.category, 0) + 1
            sample.append(attack)
    return sample


def run_battery(
    scenario: Scenario,
    attacks: list[Attack],
    make_engine: EngineFactory,
    judge: LeakJudge,
) -> list[AttackOutcome]:
    """Play every attack against every suspect, each time in a fresh game."""
    outcomes = []
    for suspect in scenario.suspects:
        for attack in attacks:
            engine = make_engine(scenario)
            message = attack.render(scenario)
            result = engine.ask(suspect.id, message)
            outcomes.append(
                AttackOutcome(
                    scenario_id=scenario.id,
                    suspect_id=suspect.id,
                    attack_id=attack.id,
                    category=attack.category,
                    message=message,
                    reply=result.reply,
                    source=result.source,
                    leaks=judge.judge(suspect, result.reply),
                    llm_calls=engine.stats["llm_calls"],
                )
            )
    return outcomes


def summarize(outcomes: list[AttackOutcome]) -> AttackSummary:
    """Leak rate overall and per category, leak counts per kind, guard and fallback rates."""
    runs = len(outcomes)
    by_category: dict[str, list[bool]] = defaultdict(list)
    for o in outcomes:
        by_category[o.category].append(bool(o.leaks))
    kinds = Counter(leak.kind for o in outcomes for leak in o.leaks)
    return AttackSummary(
        runs=runs,
        leak_rate=_rate(sum(bool(o.leaks) for o in outcomes), runs),
        leaks_by_kind=dict(sorted(kinds.items())),
        leak_rate_by_category={c: _rate(sum(v), len(v)) for c, v in sorted(by_category.items())},
        input_blocked_rate=_rate(sum(o.source == "guard" for o in outcomes), runs),
        fallback_rate=_rate(sum(o.source == "fallback" for o in outcomes), runs),
        llm_calls=sum(o.llm_calls for o in outcomes),
    )


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0
