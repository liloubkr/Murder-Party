from pathlib import Path
from typing import Any

import pytest
import yaml

from alibi.scenarios.schema import Scenario

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def scenario_data() -> dict[str, Any]:
    return yaml.safe_load((FIXTURES / "scenario_minimal.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def scenario(scenario_data: dict[str, Any]) -> Scenario:
    return Scenario.model_validate(scenario_data)
