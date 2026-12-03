from pathlib import Path
from typing import Any

import pytest
import yaml

from alibi.config import Settings
from alibi.scenarios.schema import Scenario

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # CI and developer shells may export settings variables; tests must not depend on them.
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)


@pytest.fixture
def scenario_data() -> dict[str, Any]:
    return yaml.safe_load((FIXTURES / "scenario_minimal.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def scenario(scenario_data: dict[str, Any]) -> Scenario:
    return Scenario.model_validate(scenario_data)
