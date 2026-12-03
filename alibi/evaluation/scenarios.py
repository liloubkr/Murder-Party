"""Scenario files used by the evaluation scripts."""

import logging
from pathlib import Path

from alibi.scenarios.loader import SCENARIOS_DIR, load_scenario
from alibi.scenarios.schema import Scenario

logger = logging.getLogger(__name__)

FIXTURE_PATH = Path("tests/fixtures/scenario_minimal.yaml")


def evaluation_scenarios(paths: list[Path] | None = None) -> list[Scenario]:
    """Return the scenarios to evaluate: `paths`, else the library, else the test fixture."""
    if not paths:
        paths = sorted(SCENARIOS_DIR.glob("*.yaml"))
    if not paths:
        logger.warning("no scenario in %s, using the test fixture", SCENARIOS_DIR)
        paths = [FIXTURE_PATH]
    return [load_scenario(p) for p in paths]
