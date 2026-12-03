from pathlib import Path

from alibi.config import Settings
from alibi.engine.api import GameSession
from alibi.engine.factory import create_game
from alibi.scenarios.schema import Scenario


def test_create_game_uses_settings(scenario: Scenario) -> None:
    settings = Settings(
        llm_provider="ollama",
        ollama_model="llama3.1:8b",
        max_regenerations=0,
        nli_enabled=False,
        intent_model_path=Path("missing.joblib"),
    )
    engine = create_game(scenario, settings)
    assert isinstance(engine, GameSession)
    assert engine.notebook().clue_ids == ["clue_body"]
