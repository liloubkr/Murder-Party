"""Factory used by front-ends to start a real game from the settings."""

from alibi.config import Settings, get_settings
from alibi.engine.consistency import ConsistencyChecker
from alibi.engine.game import GameEngine
from alibi.llm.client import build_client
from alibi.nlu.base import ContradictionDetector, IntentClassifier
from alibi.scenarios.schema import Scenario


def create_game(
    scenario: Scenario,
    settings: Settings | None = None,
    classifier: IntentClassifier | None = None,
    detector: ContradictionDetector | None = None,
) -> GameEngine:
    """Start a game of `scenario` with the configured LLM provider.

    Args:
        scenario: A validated scenario.
        settings: Settings to use; the environment's when omitted.
        classifier: Intent classifier; the keyword baseline when omitted.
        detector: Contradiction detector; none until the NLI model is available.

    Raises:
        ValueError: If the provider's model or API key is not configured.
    """
    settings = settings or get_settings()
    return GameEngine(
        scenario,
        build_client(settings),
        classifier=classifier,
        max_regenerations=settings.max_regenerations,
        consistency=ConsistencyChecker(scenario, detector),
    )
