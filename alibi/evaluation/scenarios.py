"""Scenario files used by the evaluation scripts."""

import logging
from pathlib import Path

import yaml

from alibi.scenarios.schema import Scenario

logger = logging.getLogger(__name__)

SCENARIOS_DIR = Path("scenarios")
FIXTURE_PATH = Path("tests/fixtures/scenario_minimal.yaml")


def load_scenario(path: Path) -> Scenario:
    """Read and validate one scenario YAML file."""
    return Scenario.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def evaluation_scenarios(paths: list[Path] | None = None) -> list[Scenario]:
    """Return the scenarios to evaluate: `paths`, else the library, else the test fixture."""
    if not paths:
        paths = sorted(SCENARIOS_DIR.glob("*.yaml"))
    if not paths:
        logger.warning("no scenario in %s, using the test fixture", SCENARIOS_DIR)
        paths = [FIXTURE_PATH]
    return [load_scenario(p) for p in paths]
