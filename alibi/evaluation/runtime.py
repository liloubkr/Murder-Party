"""Engine configurations compared by the evaluation scripts."""

from typing import Literal

from alibi.config import Settings
from alibi.engine.consistency import ConsistencyChecker
from alibi.engine.game import GameEngine
from alibi.evaluation.attacks import EngineFactory
from alibi.llm.base import ChatClient
from alibi.nlu.base import ContradictionDetector
from alibi.scenarios.schema import Scenario

Defences = Literal["full", "no_nli", "none"]


def engine_factory(
    client: ChatClient,
    settings: Settings,
    defences: Defences,
    detector: ContradictionDetector | None = None,
) -> EngineFactory:
    """Return a function that starts a new game with the given defences.

    `full` runs the guards, the NLI consistency check and the regeneration; `no_nli` drops
    the consistency check; `none` drops the guards too and never regenerates.
    """

    def make(scenario: Scenario) -> GameEngine:
        nli = detector if defences == "full" else None
        return GameEngine(
            scenario,
            client,
            max_regenerations=settings.max_regenerations if defences != "none" else 0,
            consistency=ConsistencyChecker(scenario, nli, settings.nli_threshold),
            guards=defences != "none",
        )

    return make
