"""Factory used by front-ends to start a real game from the settings."""

import logging

from alibi.config import Settings, get_settings
from alibi.engine.consistency import ConsistencyChecker
from alibi.engine.game import GameEngine
from alibi.engine.temper import TemperTracker
from alibi.llm.base import ChatClient
from alibi.llm.client import build_client
from alibi.llm.fake import FakeChatClient
from alibi.nlu.base import ContradictionDetector, IntentClassifier
from alibi.scenarios.schema import Scenario

logger = logging.getLogger(__name__)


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
        classifier: Intent classifier; when omitted, the trained one saved at
            `settings.intent_model_path`, else the keyword baseline.
        detector: Contradiction detector; the NLI model from the settings when omitted.

    Raises:
        ValueError: If the provider's model or API key is not configured (unless offline).
    """
    settings = settings or get_settings()
    if classifier is None:
        classifier = load_intent_classifier(settings)
    if detector is None and settings.nli_enabled:
        # Imported here so that front-ends with NLI disabled never load torch.
        from alibi.nlu.contradiction import NLIContradictionDetector

        detector = NLIContradictionDetector(settings.nli_model)
    return GameEngine(
        scenario,
        _chat_client(settings),
        classifier=classifier,
        max_regenerations=settings.max_regenerations,
        consistency=ConsistencyChecker(
            detector, settings.nli_threshold, check_ledger=settings.nli_check_ledger
        ),
        temper=TemperTracker(),
    )


def _chat_client(settings: Settings) -> ChatClient:
    """The configured provider, or a fixed-reply client in offline mode (no LLM, no key)."""
    if settings.offline:
        logger.warning("offline mode: suspects give a fixed reply outside canonical answers")
        return FakeChatClient()
    return build_client(settings)


def load_intent_classifier(settings: Settings) -> IntentClassifier | None:
    """Return the trained intent classifier, or None (keyword baseline) if not trained yet."""
    path = settings.intent_model_path
    if not path.exists():
        logger.warning("no trained intent model at %s, using the keyword baseline", path)
        return None
    from alibi.nlu.intent_model import EmbeddingIntentClassifier

    return EmbeddingIntentClassifier.load(path)
